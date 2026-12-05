"""A tracked demo stays usable when a setting is added, and goes stale when a setting changes."""

import copy
from dataclasses import dataclass

from lerobot.policies.flash import surface_session_config
from lerobot.policies.flash.demo_document import DemoDocument, tracking_stale_reason
from lerobot.policies.flash.experimental_surface_session import GrowingSurfaceConfig
from lerobot.policies.flash.pipeline_version import PIPELINE_VERSION
from lerobot.policies.flash.surface_session_config import defaults, validate


def tracked(settings):
    document = DemoDocument(source="demo", camera="observation.images.overhead")
    inputs = {
        "pipeline_version": PIPELINE_VERSION,
        "document": document.model_dump(mode="json"),
        "settings": settings,
        "depth_source": "sensor",
    }
    return inputs, document


def test_tracking_from_before_a_setting_existed_is_not_stale():
    earlier = copy.deepcopy(defaults())
    del earlier["surface_experiment"]["pose_from_earlier_frame"]  # saved before the setting was added
    inputs, document = tracked(earlier)
    assert tracking_stale_reason(inputs, document, settings=defaults(), depth_source="sensor") is None


def test_tracking_from_before_the_setting_existed_keeps_it_off_if_its_default_changes(monkeypatch):
    # Settings saved without the key ran with it off. If the setting's own default is later
    # turned on, such a demo must neither run live with it nor pass as current.
    @dataclass(frozen=True)
    class OnByDefault(GrowingSurfaceConfig):
        pose_from_earlier_frame: bool = True

    monkeypatch.setattr(surface_session_config, "GrowingSurfaceConfig", OnByDefault)
    earlier = copy.deepcopy(defaults())
    assert earlier["surface_experiment"]["pose_from_earlier_frame"] is True
    del earlier["surface_experiment"]["pose_from_earlier_frame"]
    assert validate(earlier)["surface_experiment"]["pose_from_earlier_frame"] is False
    inputs, document = tracked(earlier)
    assert (
        tracking_stale_reason(inputs, document, settings=defaults(), depth_source="sensor")
        == "Tracking settings changed"
    )


def test_turning_the_setting_on_makes_tracking_stale():
    # The demo's object poses and the live run must come from the same rule.
    inputs, document = tracked(defaults())
    changed = copy.deepcopy(defaults())
    changed["surface_experiment"]["pose_from_earlier_frame"] = True
    assert (
        tracking_stale_reason(inputs, document, settings=changed, depth_source="sensor")
        == "Tracking settings changed"
    )


def test_unreadable_recorded_settings_are_stale():
    inputs, document = tracked({"config": {}})
    assert (
        tracking_stale_reason(inputs, document, settings=defaults(), depth_source="sensor")
        == "Tracking settings changed"
    )
