from argparse import Namespace


def test_default_save_dirs_are_separate():
    from scripts.train_echo import DEFAULT_SAVE_DIR as ECHO_SAVE_DIR
    from scripts.train_transformer_baseline import DEFAULT_SAVE_DIR as TRANSFORMER_SAVE_DIR

    assert ECHO_SAVE_DIR == "checkpoints/echo"
    assert TRANSFORMER_SAVE_DIR == "checkpoints/transformer_baseline"
    assert ECHO_SAVE_DIR != TRANSFORMER_SAVE_DIR


def test_resolve_save_dir_keeps_explicit_value():
    from scripts.train_echo import resolve_save_dir as resolve_echo_save_dir
    from scripts.train_transformer_baseline import resolve_save_dir as resolve_transformer_save_dir

    echo_args = Namespace(save_dir="runs/custom_echo")
    transformer_args = Namespace(save_dir="runs/custom_transformer")

    assert resolve_echo_save_dir(echo_args) == "runs/custom_echo"
    assert resolve_transformer_save_dir(transformer_args) == "runs/custom_transformer"

