"""Astribot cache-only generator: same prompts, gates and masks; one session/window."""
from scripts.mask import generate_astribot_sam3_masks as original
from scripts.mask.astribot_reuse_session import WindowSessionReuse


def annotate_cached(predictor, *args, **kwargs):
    reuse = WindowSessionReuse(predictor)
    try:
        return original_annotate(reuse, *args, **kwargs)
    finally:
        reuse.close()


original_annotate = original.annotate_video


def main():


    original.GENERATION_VERSION = 'astribot_real_sam3_roles_v7_cache_only'
    original.annotate_video = annotate_cached
    return original.main()


if __name__ == '__main__':
    raise SystemExit(main())
