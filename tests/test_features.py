import numpy as np
import pytest

from src.data.feature_extractor import (FEATURE_INDEX, FEATURE_SPECS, NUM_FEATURES, URLFeatureExtractor,
                                        canonicalize, registered_domain)

ex = URLFeatureExtractor(tranco_domains={"google.com", "example.co.uk"})


@pytest.mark.parametrize("variants", [
    ["http://x.com/a?b=1", "https://x.com/a?b=1", "x.com/a?b=1", "HTTP://WWW.X.COM/a?b=1"],
    ["google.com", "https://www.google.com/", "http://google.com"],
])
def test_scheme_and_www_do_not_change_features(variants):
    vecs = [ex.extract(u) for u in variants]
    for v in vecs[1:]:
        np.testing.assert_array_equal(vecs[0], v)


def test_percent_encoded_unreserved_chars_are_normalised():
    assert canonicalize("x.com/%61dmin") == "x.com/admin"
    assert canonicalize("x.com/%7Euser") == "x.com/~user"
    assert canonicalize("x.com/a%2Fb") == "x.com/a%2Fb"   # reserved '/' stays encoded


def test_host_features_on_schemeless_url():
    v = ex.extract("secure-login.paypal.verify.tk/account")
    assert v[FEATURE_INDEX["host_length"]] == len("secure-login.paypal.verify.tk")
    assert v[FEATURE_INDEX["num_subdomains"]] == 2
    assert v[FEATURE_INDEX["tld_is_suspicious"]] == 1
    assert v[FEATURE_INDEX["num_sensitive_words"]] >= 3


def test_reputation_uses_registered_domain():
    assert ex.extract("mail.google.com/x")[FEATURE_INDEX["domain_in_tranco"]] == 1
    assert ex.extract("shop.example.co.uk")[FEATURE_INDEX["domain_in_tranco"]] == 1
    assert ex.extract("google.com.evil.tk")[FEATURE_INDEX["domain_in_tranco"]] == 0


def test_ip_port_exec():
    v = ex.extract("http://10.0.0.1:8080/payload.exe")
    assert v[FEATURE_INDEX["has_ip_address"]] == 1
    assert v[FEATURE_INDEX["has_port"]] == 1
    assert v[FEATURE_INDEX["has_exec_extension"]] == 1
    assert v[FEATURE_INDEX["num_subdomains"]] == 0


@pytest.mark.parametrize("junk", ["", "   ", "://", "http://", "\x00\x01", "a" * 5000, "[::1]:80/x", "%%%"])
def test_never_raises_and_shape_is_fixed(junk):
    v = ex.extract(junk)
    assert v.shape == (NUM_FEATURES,) and v.dtype == np.float32 and np.isfinite(v).all()


def test_values_respect_schema_bounds():
    urls = ["x.com", "a-b-c.d1.e2.xyz/p/q?r=1&s=2", "1.2.3.4/x.exe", "bit.ly/abc"]
    X = ex.extract_batch(urls)
    for j, spec in enumerate(FEATURE_SPECS):
        assert (X[:, j] >= 0).all()
        if spec.upper is not None:
            assert (X[:, j] <= spec.upper).all()
        if spec.kind in ("int", "bool"):
            np.testing.assert_array_equal(X[:, j], np.round(X[:, j]))


def test_registered_domain_grouping():
    assert registered_domain("https://a.b.example.co.uk/x") == "example.co.uk"
    assert registered_domain("www.Example.com") == "example.com"

