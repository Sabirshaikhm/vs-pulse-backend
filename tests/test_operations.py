"""Validate requests before starting the response stream."""
import pytest

from backend.operations import parse_arguments


@pytest.mark.parametrize(
    "operation, body",
    [
        ("health", b"{}"),
        ("media", b'[["vid_1"], {}]'),
        ("data_manager.delete_video", b'[["../invalid"], {}]'),
        ("report_generator.export_report_json", b'[[{}], {"prefix":"custom"}]'),
        ("video_processor.process_video", b'[["vid_1"], {"progress_callback":1}]'),
    ],
)
def test_invalid_arguments(operation, body):
    with pytest.raises((ValueError, TypeError)):
        parse_arguments(operation, body)
