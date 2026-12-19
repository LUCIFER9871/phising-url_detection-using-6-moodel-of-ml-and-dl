"""
tests/test_phishguard.py -- Automated unit & integration tests for PhishGuard AI v2.0.
Run with: python -m unittest discover -s tests -v
"""

import os
import py_compile
import sys
import unittest
import warnings

import joblib
import numpy as np

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import FEATURE_NAMES, LEGIT_LABEL, MODELS_DIR, PHISHING_LABEL
from url_analyzer import (
    analyze_message_cues,
    analyze_url,
    defang_url,
    extract_urls_from_text,
    normalize_url,
    refang_url,
    split_domain,
)


class TestURLParsingAndDefanging(unittest.TestCase):
    def test_defang_and_refang_roundtrip(self):
        orig = "https://secure.example.com/login?a=1"
        defanged = defang_url(orig)
        self.assertIn("hxxps://", defanged)
        self.assertIn("[.]", defanged)
        self.assertEqual(refang_url(defanged), orig)

    def test_normalize_bare_domain(self):
        norm, has_scheme = normalize_url("example.com/path")
        self.assertEqual(norm, "http://example.com/path")
        self.assertFalse(has_scheme)

    def test_split_multipart_tld(self):
        sub, reg, tld = split_domain("login.paypal.com.evil.co.uk")
        self.assertEqual(sub, "login.paypal.com")
        self.assertEqual(reg, "evil.co.uk")
        self.assertEqual(tld, "co.uk")

        sub2, reg2, tld2 = split_domain("www.onlinesbi.sbi")
        self.assertEqual(sub2, "www")
        self.assertEqual(reg2, "onlinesbi.sbi")
        self.assertEqual(tld2, "sbi")

    def test_empty_input(self):
        r = analyze_url("   ")
        self.assertEqual(r.verdict, "Invalid Input")
        self.assertEqual(r.risk_score, 0)


class TestPhishingDetectionEngine(unittest.TestCase):
    def test_legitimate_urls_score_safe(self):
        legit = [
            "https://www.google.com",
            "https://accounts.google.com/signin",
            "https://github.com/openai/openai-python",
            "https://www.bbc.co.uk/news",
            "https://www.amazon.in/dp/B09G9BL5CP",
            "https://www.paypal.com/us/home",
            "https://www.onlinesbi.sbi/",
            "https://www.wikipedia.org/wiki/Phishing",
            "https://www.uni-mainz.de",
        ]
        for u in legit:
            with self.subTest(url=u):
                r = analyze_url(u)
                self.assertLess(r.risk_score, 22, f"False positive on {u}: score={r.risk_score}")
                self.assertFalse(r.is_phishing)

    def test_phishing_urls_flagged_high_or_critical(self):
        phish = [
            "https://secure-login-paypal.com/update-account-verification",
            "https://paypal.com.verify-account.xyz/login",
            "http://192.168.1.10/paypal/login.php",
            "https://fb-restriction-case-97be5.web.app/",
            "http://www.shprakserf.gq",
            "https://arnazon-security.top/signin",
            "hxxps://sbi-kyc-update[.]tk/verify",
            "http://paypal.com@evil-login.xyz/auth",
            "https://xn--pple-43d.com/login",
            "https://invoice-viewer.xyz/bill.pdf.exe",
            "javascript:alert(1)",
        ]
        for u in phish:
            with self.subTest(url=u):
                r = analyze_url(u)
                self.assertGreaterEqual(r.risk_score, 45, f"Missed phishing {u}: score={r.risk_score}")
                self.assertTrue(r.is_phishing)

    def test_shortener_flagged_caution(self):
        r = analyze_url("https://bit.ly/3xAbCdE")
        self.assertGreaterEqual(r.risk_score, 22)

    def test_message_extraction_defanged_url_and_cues(self):
        msg = (
            "URGENT: Your SBI account will be suspended within 24 hours! "
            "Verify your KYC immediately at hxxps://sbi-kyc-update[.]tk/verify "
            "or contact support@fakebank.com."
        )
        urls = extract_urls_from_text(msg)
        self.assertEqual(urls, ["hxxps://sbi-kyc-update[.]tk/verify"])
        cues = analyze_message_cues(msg)
        self.assertGreaterEqual(len(cues), 3)

    def test_phiusiil_legit_demo_samples_zero_false_positives(self):
        ds = joblib.load(os.path.join(MODELS_DIR, "demo_samples.pkl"))
        legit_samples = [s for s in ds if s["true_label"] == LEGIT_LABEL]
        self.assertEqual(len(legit_samples), 50)
        false_positives = [s["url"] for s in legit_samples if analyze_url(s["url"]).risk_score >= 22]
        self.assertEqual(false_positives, [], f"Unexpected false positives: {false_positives}")


class TestSavedModelsAndLabels(unittest.TestCase):
    def test_ml_models_match_verified_phiusiil_labels(self):
        ds = joblib.load(os.path.join(MODELS_DIR, "demo_samples.pkl"))
        X = np.array([s["features_scaled"] for s in ds], dtype=np.float32)
        y = np.array([int(s["true_label"]) for s in ds], dtype=int)

        self.assertEqual(len(FEATURE_NAMES), X.shape[1])
        self.assertEqual(set(np.unique(y)), {PHISHING_LABEL, LEGIT_LABEL})

        for fn in ("xgboost.pkl", "random_forest.pkl", "lightgbm.pkl"):
            with self.subTest(model=fn):
                m = joblib.load(os.path.join(MODELS_DIR, fn))
                p_legit = m.predict_proba(X)[:, 1]
                pred = (p_legit >= 0.5).astype(int)
                acc = float((pred == y).mean())
                self.assertEqual(acc, 1.0, f"{fn} accuracy dropped to {acc}")

                # Explicitly verify phishing sample[0] gets high P(Phishing)
                p_phish_0 = 1.0 - float(p_legit[0])
                self.assertEqual(y[0], PHISHING_LABEL)
                self.assertGreater(p_phish_0, 0.99)

                # Explicitly verify legit sample[50] gets high P(Legitimate)
                self.assertEqual(y[50], LEGIT_LABEL)
                self.assertGreater(float(p_legit[50]), 0.99)


class TestSyntaxAllScripts(unittest.TestCase):
    def test_all_python_files_compile(self):
        files = [
            "app.py",
            "url_analyzer.py",
            "config.py",
            "01_eda.py",
            "02_preprocessing.py",
            "03_train_ml.py",
            "04_train_dl.py",
            "05_evaluate.py",
            "06_explainability.py",
        ]
        for fn in files:
            with self.subTest(file=fn):
                py_compile.compile(os.path.join(ROOT, fn), doraise=True)


if __name__ == "__main__":
    unittest.main()
