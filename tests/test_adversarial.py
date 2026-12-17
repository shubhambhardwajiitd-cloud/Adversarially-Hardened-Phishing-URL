import random

import numpy as np
import torch

from src.adversarial.feature_attack import FeatureConstraints, pgd_features
from src.adversarial.mutations import ALL_OPS, ALLOWED_OPS, HOST_OPS, _split, apply_op
from src.adversarial.string_attack import AdaptiveAttacker
from src.data.feature_extractor import FEATURE_INDEX, NUM_FEATURES, canonicalize
from src.model.networks import HybridDefender

URLS = [
    "http://secure-login.paypal-verify.tk/account/login.php?user=1",
    "mitsui-jyuku.mixh.jp/uploads/payload.exe",
    "http://victim-site.fr/index.php?option=com_content&id=54",
]


def test_every_op_changes_the_canonical_url_or_returns_none():
    rng = random.Random(0)
    for url in URLS:
        for op in range(len(ALL_OPS)):
            out = apply_op(url, op, rng)
            assert out is None or canonicalize(out) != canonicalize(url)


def test_defacement_never_changes_host():
    rng = random.Random(1)
    url = URLS[2]
    host = _split(canonicalize(url))[0]
    for _ in range(200):
        op = rng.choice(ALLOWED_OPS[1])
        out = apply_op(url, op, rng)
        if out:
            assert _split(canonicalize(out))[0] == host
    assert not set(ALLOWED_OPS[1]) & set(range(len(HOST_OPS)))


def test_malware_payload_stays_last_segment_after_append():
    rng = random.Random(2)
    out = apply_op(URLS[1], [o.__name__ for o in ALL_OPS].index("append_segment"), rng)
    assert out.endswith("payload.exe")


def test_adaptive_attacker_learns_the_op_that_works():
    # toy defender: score drops only when a subdomain is added
    def score_fn(urls, classes):
        return np.array([0.9 - 0.2 * canonicalize(u).count(".") for u in urls])
    att = AdaptiveAttacker(seed=0)
    res = att.attack(["evil.tk/a"] * 50, np.zeros(50, dtype=int), score_fn, lambda s, c: s < 0.3, budget=3)
    assert res.evasion_rate > 0.9
    pol = att.policy()["0"]
    assert pol["add_subdomain"] == max(pol.values())


def test_pgd_respects_epsilon_bounds_and_immutables():
    torch.manual_seed(0)
    m = HybridDefender(NUM_FEATURES, 1, hidden=(16,))
    cons = FeatureConstraints()
    raw = cons.realise(torch.rand(64, NUM_FEATURES) * 5)   # start from values a real URL can have
    raw[:, FEATURE_INDEX["domain_in_tranco"]] = 1.0
    m.scaler.fit(raw.numpy())
    ids = torch.randint(2, 90, (64, 40))
    hc = m.char(ids)
    z = m.scaler(raw)
    z_adv = pgd_features(m, hc, z, torch.ones(64), cons, eps=0.3, steps=5)
    d = (z_adv - z).abs()
    assert (d <= 0.3 + 1e-5).all()
    assert (d[:, FEATURE_INDEX["domain_in_tranco"]] == 0).all()
    x = cons.realise(m.scaler.inverse(z_adv))
    assert (x >= 0).all()
    i = FEATURE_INDEX
    assert (x[:, i["url_length"]] >= x[:, i["host_length"]] + x[:, i["path_length"]] + x[:, i["query_length"]]).all()
    for name in ("num_dots", "has_port"):
        assert torch.equal(x[:, i[name]], x[:, i[name]].round())
