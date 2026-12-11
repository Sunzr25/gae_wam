"""Existing ImageWAM trainer plus fixed, action-only offline validation."""
import json
import logging
import random
import time
from pathlib import Path

import hydra
import numpy as np
import torch

import gae_wam.runtime as runtime
from gae_wam.datasets.astribot_basketball import HORIZON, POSE_STARTS, rotation_matrix
from gae_wam.trainer import Wan22Trainer
from gae_wam.utils.config_resolvers import register_default_resolvers


class BasketballTrainer(Wan22Trainer):
    @torch.no_grad()
    def evaluate(self):
        model = self.accelerator.unwrap_model(self.model)
        was_training = model.dit.training
        model.eval()
        dataset = self.val_dataset
        local = []
        rng_state, py_state = np.random.get_state(), random.getstate()
        try:

            with torch.random.fork_rng(devices=[self.accelerator.device.index]):
                for j in range(self.eval_num_samples):
                    i = self.accelerator.process_index * self.eval_num_samples + j
                    ep = i % len(dataset.records)
                    fraction = .25 if i < len(dataset.records) else .75
                    t = min(int(dataset.records[ep]["frames"]*fraction), dataset.records[ep]["frames"]-1)
                    idx = int(dataset.ends[ep-1] if ep else 0) + t
                    s = dataset[idx]
                    state, commands = dataset.arrays[ep]
                    torch.manual_seed(20260907+i)
                    torch.cuda.manual_seed(20260907+i)
                    with self.accelerator.autocast():
                        loss, loss_metrics = model.training_loss(self._to_batched_eval_sample(s))
                        start = time.perf_counter()
                        pred = model.infer_action(
                            prompt=None, input_image=s["video"][:,0].unsqueeze(0),
                            action_horizon=HORIZON, proprio=s["proprio"][0],
                            context=s["text_hidden_states"], context_mask=s["text_attention_mask"],
                            num_inference_steps=self.eval_num_inference_steps, seed=20260907+i)
                        torch.cuda.synchronize()
                    prediction = pred["action"].float().cpu().reshape(HORIZON,34)
                    assert torch.isfinite(prediction).all() and torch.isfinite(loss)
                    absolute = dataset.processor.absolute_commands(prediction, state[t])
                    valid = min(HORIZON,len(state)-t)
                    target = commands[t:t+valid]
                    xyz, angle = [], []
                    for p in (9,19):
                        xyz.extend(np.linalg.norm(absolute[:valid,p:p+3]-target[:,p:p+3],axis=-1).tolist())
                        rel = rotation_matrix(absolute[:valid,p+3:p+9]) @ np.swapaxes(rotation_matrix(target[:,p+3:p+9]),-1,-2)
                        angle.extend(np.degrees(np.arccos(np.clip((np.trace(rel,axis1=-2,axis2=-1)-1)/2,-1,1))).tolist())
                    local.append(dict(eval_index=i, episode_index=dataset.records[ep]["episode_index"],
                        frame=t, val_loss=float(loss), normalized_action_mse=float(((prediction[:valid]-s['action'][:valid])**2).mean()),
                        arm_position_error_cm=float(np.mean(xyz)*100), arm_rotation_error_deg=float(np.mean(angle)),
                        gripper_mae_0_100=float(np.abs(absolute[:valid,[18,28]]-target[:,[18,28]]).mean()),
                        action_only_seconds=time.perf_counter()-start))
        finally:
            np.random.set_state(rng_state)
            random.setstate(py_state)
            if was_training:
                self._set_dit_only_train_mode()
        all_rows = [None] * self.accelerator.num_processes
        if torch.distributed.is_initialized():
            torch.distributed.all_gather_object(all_rows, local)
        else:
            all_rows=[local]
        if self.accelerator.is_main_process:
            rows=[r for shard in all_rows for r in shard]
            metrics={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ('eval_index','episode_index','frame')}
            report=dict(step=self.global_step, samples=len(rows), metrics=metrics, rows=rows,
                        protocol="fixed held-out-batch windows; current RGB/state/text only; no GT action/future image in infer_action; no robot rollout")
            path=Path(self.output_dir)/'eval'/f'action_only_step_{self.global_step:06d}.json'
            path.write_text(json.dumps(report,indent=2))
            logging.getLogger(__name__).info('[basketball-action-only] step=%d %s',self.global_step,json.dumps(metrics))
            self._tensorboard_log({f'offline_action_only/{k}':v for k,v in metrics.items()})

        return None

    def train(self):
        super().train()
        if self.global_step and self.global_step % self.eval_every:
            self.evaluate()


register_default_resolvers()


@hydra.main(config_path="../../configs", config_name="train", version_base="1.3")
def main(cfg):
    runtime.Wan22Trainer = BasketballTrainer
    runtime.run_training(cfg)


if __name__ == '__main__':
    main()
