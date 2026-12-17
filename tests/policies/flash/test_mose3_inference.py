"""Compare accelerated camera inputs with their original implementations."""

import numpy as np
import torch


def test_cached_window_keeps_frame_order_and_invalidates_on_growth():
    from types import SimpleNamespace

    from lerobot.policies.flash.mose3_window import LiveWindow

    class Encoder(torch.nn.Module):
        def forward(self, images, *, is_training):
            return {"x_norm_patchtokens": 2 * images}

    class Model:
        base = SimpleNamespace(encoder=Encoder())

        def __call__(self, batch, query_frame_idx):
            return self.base.encoder(batch[0], is_training=True)["x_norm_patchtokens"]

    window = LiveWindow()
    mask = np.zeros((294, 518), bool)
    mask[100:140, 220:300] = True
    window.update([mask])
    first = window.region
    model = Model()
    for ids in ([1, 2, 3, 4], [1, 2, 4, 5]):
        images = torch.tensor(ids)[None, :, None]
        torch.testing.assert_close(window.predict(model, ids, images), 2 * images[0])
    assert window.hits == 2
    window.update([])
    assert window.region == first
    mask[:20, :30] = True
    window.update([mask])
    assert window.region[:2] == (0, 0)
    assert window.region[2:] == first[2:]
    assert not window.features
    images = images + 20
    torch.testing.assert_close(window.predict(model, ids, images), 2 * images[0])
    assert window.hits == 0
    # A later uncropped inference must not be intercepted.
    torch.testing.assert_close(model(images, 0), 2 * images[0])
