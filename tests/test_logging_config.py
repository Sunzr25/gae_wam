import logging

from gae_wam.utils.logging_config import setup_logging


def test_training_record_prefix_is_not_consumed_as_rich_markup(capsys):
    root_logger = logging.getLogger()
    previous_handlers = list(root_logger.handlers)
    previous_level = root_logger.level
    try:
        setup_logging(
            is_main_process=True,
            preserve_hydra_handlers=False,
            rich_handler_kwargs={
                "show_time": False,
                "show_level": False,
                "show_path": False,
            },
        )
        logging.getLogger("target3d-test").info(
            "[train] epoch=0 step=1/1"
        )
        captured = capsys.readouterr()
        assert "[train] epoch=0 step=1/1" in (captured.out + captured.err)
    finally:
        root_logger.handlers.clear()
        root_logger.handlers.extend(previous_handlers)
        root_logger.setLevel(previous_level)
