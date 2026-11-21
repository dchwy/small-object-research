"""Kaggle YOLOX-S/SimOTA baseline. Run --help for commands."""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

COMMIT = '6ddff4824372906469a7fae2dc3206c7aa4bbaee'


def lr_at(step, steps_per_epoch, cfg):
    warm = cfg['warmup_epochs'] * steps_per_epoch
    total = cfg['epochs'] * steps_per_epoch
    peak = cfg['lr']
    if step <= warm:
        return peak * (step / warm) ** 2
    progress = min(1., (step - warm) / (total - warm))
    return peak * (.05 + .95 * (1 + math.cos(math.pi * progress)) / 2)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding='utf-8')


def compatible_pretrained(target, source):
    # Only the three COCO classification output layers may differ (80 -> 8).
    reset = {f'head.cls_preds.{i}.{part}' for i in range(3) for part in ('weight', 'bias')}
    missing = set(target) - set(source)
    unexpected = set(source) - set(target)
    mismatched = {k for k in target.keys() & source.keys() if target[k].shape != source[k].shape}
    if missing or unexpected or mismatched != reset:
        raise RuntimeError(f'Unexpected pretrained architecture: missing={missing}, extra={unexpected}, shapes={mismatched}')
    return {k: source[k] for k in target if k not in reset}, sorted(reset)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--mode', choices=['benchmark', 'train', 'eval'], required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--resume')
    parser.add_argument('--checkpoint')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--save-every', type=int, default=200)
    parser.add_argument('--max-hours', type=float, default=2.0)
    parser.add_argument('--max-new-steps', type=int)

    args = parser.parse_args()
    assert args.save_every > 0 and args.max_hours > 0
    cfg = json.loads(Path(args.config).read_text())
    assert args.seed in cfg['seeds']
    assert not args.resume or args.mode == 'train'
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.resume and args.mode != 'eval':
        raise RuntimeError('Output exists. Use a new directory or --resume.')
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(cfg['yolox_repo'])
    sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    assert sha == COMMIT, sha
    assert not subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True).strip()
    sys.path.insert(0, str(repo))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from yolox.data import COCODataset, TrainTransform, ValTransform
    from yolox.exp import get_exp
    from yolox.utils import ModelEMA, postprocess
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    assert torch.cuda.is_available(), 'Enable Kaggle GPU.'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data = Path(cfg['data'])
    train_path = data / 'annotations/aitodv2_train.json'
    val_path = data / 'annotations/aitodv2_val.json'
    train_json = json.loads(train_path.read_text())
    counts = Counter(a['image_id'] for a in train_json['annotations'])
    max_labels = max(50, max(counts.values()))
    cfg = dict(cfg, seed=args.seed, yolox_commit=sha, max_labels=max_labels,
               train_sha256=digest(train_path), val_sha256=digest(val_path),
               script_sha256=digest(__file__))
    write_json(out / 'environment.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0), python=sys.version))
    train = COCODataset(data_dir=str(data), json_file=train_path.name, name='images',
        img_size=(800,800), cache=False,
        preproc=TrainTransform(max_labels=max_labels, flip_prob=.5, hsv_prob=1.))
    val = COCODataset(data_dir=str(data), json_file=val_path.name, name='images',
        img_size=(800,800), cache=False, preproc=ValTransform(legacy=False))
    assert train.class_ids == val.class_ids and len(train.class_ids) == 8
    expected = ['airplane','bridge','storage-tank','ship','swimming-pool','vehicle','person','wind-mill']
    assert list(train._classes) == expected and list(val._classes) == expected
    cfg['class_ids'] = [int(x) for x in train.class_ids]
    cfg['classes'] = expected
    diagnostic_ids = sorted(random.Random(cfg['diagnostic_seed']).sample(
        [int(x) for x in train.ids], min(128,len(train))))
    write_json(out / 'diagnostic_train_ids.json', dict(split='train', image_ids=diagnostic_ids,
        seed=cfg['diagnostic_seed'], augmentation=False))
    exp = get_exp(None, 'yolox-s')
    exp.num_classes = 8
    exp.input_size = exp.test_size = (800,800)
    exp.warmup_epochs = cfg['warmup_epochs']
    exp.momentum = cfg['momentum']
    exp.weight_decay = cfg['weight_decay']
    exp.basic_lr_per_img = cfg['lr'] / cfg['batch']
    model = exp.get_model().cuda()
    assert cfg['initialization'] == 'COCO_pretrained_YOLOX_S_full_finetune'
    # Official YOLOX release; never silently fall back to random initialization.
    pretrained = Path('/kaggle/working/pretrained/yolox_s.pth')
    pretrained.parent.mkdir(parents=True, exist_ok=True)
    if not pretrained.is_file():
        temp_pretrained = pretrained.with_suffix('.download')
        torch.hub.download_url_to_file(cfg['pretrained_url'], str(temp_pretrained))
        temp_pretrained.replace(pretrained)
    cfg['pretrained_sha256'] = digest(pretrained)
    if not (args.resume or args.checkpoint):
        weights = torch.load(pretrained, map_location='cpu', weights_only=True)['model']
        compatible, reset_keys = compatible_pretrained(model.state_dict(), weights)
        result = model.load_state_dict(compatible, strict=False)
        assert set(result.missing_keys) == set(reset_keys) and not result.unexpected_keys
        write_json(out/'pretrained_load.json', dict(
            source=cfg['pretrained_url'], sha256=cfg['pretrained_sha256'],
            loaded_tensors=len(compatible), reinitialized_keys=reset_keys,
            source_classes=80, target_classes=8, trainable='all_parameters'))
        print('PRETRAINED LOADED:', len(compatible), 'tensors; reset:', reset_keys, flush=True)
        del weights, compatible
    assert all(p.requires_grad for p in model.parameters())
    optimizer = exp.get_optimizer(cfg['batch'])  # upstream BN/weight/bias groups + Nesterov
    ema = ModelEMA(model)
    scaler = torch.amp.GradScaler('cuda')
    epoch_start, best, global_step = 0, -1., 0
    resume_batch = 0
    resume_rng = None
    steps_per_epoch = math.ceil(len(train)/cfg['batch'])
    cfg['steps_per_epoch'] = steps_per_epoch

    def save(path, epoch, next_batch=0):
        state = dict(model=model.state_dict(), ema=ema.ema.state_dict(), ema_updates=ema.updates,
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
            next_batch=next_batch, checkpoint_format=2,
            global_step=global_step, best_ap=best, config=cfg,
            scheduler=dict(kind='quadratic_warmup_cosine', completed_steps=global_step),
            rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                     torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()))
        temp = path.with_suffix('.tmp')
        torch.save(state, temp)
        temp.replace(path)

    def evaluate(epoch):
        ema.ema.eval()
        rows = []
        loader = DataLoader(val, batch_size=cfg['batch'], shuffle=False, num_workers=0)
        with torch.inference_mode():
            for images, _, sizes, ids in loader:
                detections = postprocess(ema.ema(images.cuda().float()), 8,
                                        cfg['confidence'], cfg['nms'])
                for det,h,w,i in zip(detections,*sizes,ids):
                    if det is None:
                        continue
                    scale = min(800/int(h),800/int(w))
                    for x1,y1,x2,y2,obj,cls,k in det.cpu().tolist():
                        rows.append(dict(image_id=int(i),category_id=int(val.class_ids[int(k)]),
                            bbox=[x1/scale,y1/scale,(x2-x1)/scale,(y2-y1)/scale],score=obj*cls))
        folder = out / f'eval_epoch_{epoch:03d}'
        folder.mkdir(exist_ok=True)
        write_json(folder/'predictions.json',rows)
        gt = val.coco
        gt.dataset.setdefault('info',{})
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt = COCO()
            dt.dataset = dict(images=copy.deepcopy(gt.dataset['images']),
                categories=copy.deepcopy(gt.dataset['categories']), annotations=[])
            dt.createIndex()
        evaluator = COCOeval(gt,dt,'bbox')
        # Half-open size bins, expressed as area intervals in original coordinates.
        ranges = [[0,1e10],[4,np.nextafter(64.,-np.inf)],
                  [64,np.nextafter(256.,-np.inf)],[256,np.nextafter(1024.,-np.inf)],
                  [1024,np.nextafter(4096.,-np.inf)]]
        names = ['all','very_tiny','tiny','small','medium']
        evaluator.params.areaRng = ranges
        evaluator.params.areaRngLbl = names
        evaluator.params.maxDets = [1,10,cfg['max_dets']]
        evaluator.evaluate()
        evaluator.accumulate()
        precision = evaluator.eval['precision']  # IoU, recall, class, area, maxDets
        result = []
        for a,name in enumerate(names):
            entry = dict(size_bin=name)
            for metric,t in [('AP',None),('AP50',.5),('AP75',.75)]:
                values = precision[:,:,:,a,-1]
                if t is not None:
                    values = values[np.isclose(evaluator.params.iouThrs,t)]
                values = values[values>=0]
                entry[metric] = float(values.mean()*100) if values.size else None
            result.append(entry)
        write_json(folder/'metrics.json',dict(epoch=epoch,weight='EMA',metrics=result,
            evaluation='custom COCO diagnostic on clean val, not verified AI-TOD benchmark',
            area_ranges=ranges,max_dets=cfg['max_dets'],confidence=cfg['confidence'],
            nms=cfg['nms'],images=len(val),detections=len(rows),unit='0-100'))
        with (folder/'ap_by_size.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['size_bin','AP','AP50','AP75'])
            writer.writeheader(); writer.writerows(result)
        print('VALIDATION',epoch,result,flush=True)
        return result[0]['AP']

    if args.resume or args.checkpoint:
        path = args.resume or args.checkpoint
        # Only load trusted checkpoints generated by the team.
        state = torch.load(path,map_location='cpu',weights_only=False)
        assert state['config'] == cfg, 'Protocol/data/code changed; do not silently resume.'
        model.load_state_dict(state['model'])
        ema.ema.load_state_dict(state['ema'])
        ema.updates = state['ema_updates']
        epoch_start, best, global_step = state['epoch'], state['best_ap'], state['global_step']
        resume_batch = state.get('next_batch', 0)
        assert 0 <= resume_batch <= steps_per_epoch
        assert global_step == epoch_start * steps_per_epoch + resume_batch
        resume_rng = state['rng']
        if args.resume:
            optimizer.load_state_dict(state['optimizer'])
            scaler.load_state_dict(state['scaler'])
            random.setstate(state['rng']['python']); np.random.set_state(state['rng']['numpy'])
            torch.set_rng_state(state['rng']['torch']); torch.cuda.set_rng_state_all(state['rng']['cuda'])
    write_json(out/'config.json',cfg)
    if args.mode == 'eval':
        assert args.checkpoint, 'Supply --checkpoint'
        assert resume_batch == 0, 'Use an epoch-complete checkpoint for standalone evaluation.'
        evaluate(epoch_start)
        return
    stop = min(cfg['epochs'],args.stop_after_epoch or cfg['epochs'])
    log = out/'train_steps.csv'
    if args.resume and log.exists():
        # Remove log records beyond the last committed epoch after an interrupted session.
        with log.open(newline='') as f:
            reader=csv.DictReader(f); fields=reader.fieldnames
            retained=[r for r in reader if int(r['step'])<=global_step]
        with log.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(retained)
    start_time=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    session_start_step = global_step
    def end_segment(reason):
        write_json(out/'segment_status.json', dict(reason=reason, global_step=global_step,
            elapsed_seconds=time.monotonic()-start_time, checkpoint='last.pth',
            target_epochs=cfg['epochs'], complete=(global_step == cfg['epochs']*steps_per_epoch and resume_batch == 0)))
        print('SEGMENT SAVED:', reason, 'step', global_step, flush=True)
    for epoch in range(epoch_start,stop):
        # Epoch-keyed RNG, zero workers: reproducible order/augmentation on epoch-boundary resume.
        epoch_seed=args.seed+epoch*100003
        random.seed(epoch_seed);np.random.seed(epoch_seed);torch.manual_seed(epoch_seed)
        generator=torch.Generator().manual_seed(epoch_seed)
        order=torch.randperm(len(train),generator=generator).tolist()
        if args.mode=='benchmark' and epoch==0:
            dense_index=list(train.ids).index(max(counts,key=counts.get))
            order.remove(dense_index);order.insert(0,dense_index)
        loader=DataLoader(Subset(train,order),batch_size=cfg['batch'],shuffle=False,
                          num_workers=0,pin_memory=True, generator=torch.Generator().manual_seed(epoch_seed+1))
        model.train()
        with log.open('a',newline='') as f:
            writer=csv.writer(f)
            if f.tell()==0:writer.writerow(['epoch','step','loss','lr','seconds','amp_skipped'])
            iterator = iter(loader)
            first_batch = resume_batch if epoch == epoch_start else 0
            # Replay preprocessing for skipped batches only; never replay optimizer updates.
            # This preserves TrainTransform RNG with num_workers=0.
            for _ in range(first_batch):
                next(iterator)
            if first_batch and resume_rng is not None:
                random.setstate(resume_rng['python']); np.random.set_state(resume_rng['numpy'])
                torch.set_rng_state(resume_rng['torch']); torch.cuda.set_rng_state_all(resume_rng['cuda'])
            for batch_index in range(first_batch, steps_per_epoch):
                tick=time.monotonic()
                images,targets,_,_ = next(iterator)

                global_step+=1
                lr=lr_at(global_step,steps_per_epoch,cfg)
                for group in optimizer.param_groups:group['lr']=lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    losses=model(images.cuda().float(),targets.cuda().float())
                    loss=losses['total_loss']
                assert torch.isfinite(loss),'Nonfinite loss'
                scaler.scale(loss).backward()
                old_scale=scaler.get_scale()
                scaler.step(optimizer);scaler.update()
                skipped=scaler.get_scale()<old_scale
                if not skipped:ema.update(model)
                torch.cuda.synchronize()
                writer.writerow([epoch+1,global_step,float(loss.detach()),lr,time.monotonic()-tick,int(skipped)])
                if global_step%20==0:
                    f.flush();print('step',global_step,'loss',float(loss.detach()),'GiB',torch.cuda.max_memory_allocated()/2**30,flush=True)
                if args.mode == 'train':
                    resume_batch = batch_index + 1
                    if global_step % args.save_every == 0:
                        save(out/'last.pth', epoch, resume_batch)
                        f.flush()
                    reached_time = time.monotonic()-start_time >= args.max_hours*3600
                    reached_steps = args.max_new_steps is not None and global_step-session_start_step >= args.max_new_steps
                    if reached_time or reached_steps:
                        save(out/'last.pth', epoch, resume_batch)
                        f.flush()
                        end_segment('time_budget' if reached_time else 'step_budget')
                        return
                if args.mode=='benchmark' and global_step>=args.steps:
                    elapsed=time.monotonic()-start_time
                    write_json(out/'benchmark.json',dict(steps=global_step,seconds=elapsed,
                        seconds_per_step=elapsed/global_step,peak_gpu_gib=torch.cuda.max_memory_allocated()/2**30,
                        estimated_100_epoch_hours=elapsed/global_step*steps_per_epoch*cfg['epochs']/3600,
                        excludes_validation_time=True,not_official_training=True))
                    return
        completed=epoch+1
        # Persist before validation too; next_batch==steps_per_epoch means validation pending.
        save(out/'last.pth',epoch,steps_per_epoch)
        if completed%cfg['eval_interval']==0 or completed==cfg['epochs']:
            ap=evaluate(completed)
            if ap is not None and ap>best:
                best=ap;save(out/'best_val.pth',completed)
        resume_batch = 0
        resume_rng = None
        save(out/'last.pth',completed)
        if completed in [5,25,50,100]:save(out/f'epoch_{completed:03d}.pth',completed)
        print('Saved epoch',completed,flush=True)
        if time.monotonic()-start_time >= args.max_hours*3600:
            end_segment('time_budget_after_epoch')
            return
    end_segment('training_complete' if stop==cfg['epochs'] else 'epoch_limit')
    print('Finished through epoch',stop,'of',cfg['epochs'],flush=True)


if __name__=='__main__':
    main()
