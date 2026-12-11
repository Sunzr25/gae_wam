"""Four-family PnP ImageWAM, same 34D action codec, final-only 30k training."""
import hydra
import gae_wam.runtime as runtime
from scripts.flux2.train_astribot_towel_fluxinit import TowelFluxInitTrainer, validate_config


@hydra.main(config_path=None, config_name='train', version_base='1.3')
def main(cfg):
    validate_config(cfg)
    if (cfg.model.mask_enabled or cfg.model.get('geometric_effect')
            or cfg.batch_size != 8 or cfg.gradient_accumulation_steps != 1
            or cfg.model.qwen_context_len != 512):
        raise ValueError('PnP ImageWAM fixes global64 on eight GPUs, Qwen512 and no mask/teacher')
    runtime.Wan22Trainer = TowelFluxInitTrainer
    runtime.run_training(cfg)


if __name__ == '__main__':
    main()
