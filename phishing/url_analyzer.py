"""
url_analyzer.py -- Real-Time, Offline-Safe Phishing URL & Message Analysis Engine.

Analyzes any arbitrary URL (or extracts URLs from SMS/email/WhatsApp messages)
purely from its string representation -- zero network calls, zero malware exposure,
instant results for everyday users, IT admins, and security analysts.

Key capabilities:
- Smart URL normalization (bare domains, defanged hxxp/[.] links, whitespace, IPs)
- Accurate multi-part public suffix & registrable domain extraction
- Exact URL-level lexical feature extraction (aligned with PhiUSIIL URL features)
- Brand impersonation & typosquatting detection (global + Indian banking/UPI brands)
- Homograph / punycode / mixed-script / obfuscation / credential-@ / IP checks
- Risky TLD, URL shortener, abused free-hosting, non-standard port, double-extension checks
- Suspicious path/query keyword & urgency-message analysis
- Calibrated 0-100 Risk Score, Verdict, Category Breakdown, Plain-English Findings,
  Actionable Safety Advice, URL Anatomy Breakdown, and Safe Defanged Output
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse, unquote


# ─────────────────────────────────────────────────────────────
# Reference Knowledge Bases (Offline, Zero External Calls)
# ─────────────────────────────────────────────────────────────

# Common multi-part public suffixes so registrable domains are parsed accurately
MULTIPART_SUFFIXES = frozenset({
    "co.uk", "org.uk", "gov.uk", "ac.uk", "me.uk", "net.uk", "sch.uk",
    "co.in", "net.in", "org.in", "gov.in", "ac.in", "edu.in", "nic.in", "res.in", "gen.in", "firm.in",
    "com.au", "net.au", "org.au", "edu.au", "gov.au", "id.au",
    "co.jp", "ne.jp", "or.jp", "ac.jp", "go.jp",
    "co.nz", "net.nz", "org.nz", "govt.nz", "ac.nz",
    "co.za", "org.za", "gov.za", "net.za",
    "com.br", "net.br", "org.br", "gov.br",
    "com.mx", "org.mx", "gob.mx",
    "com.sg", "edu.sg", "gov.sg", "org.sg",
    "com.hk", "edu.hk", "gov.hk", "org.hk",
    "com.cn", "net.cn", "org.cn", "gov.cn", "edu.cn",
    "com.tr", "org.tr", "gov.tr", "edu.tr",
    "com.pk", "org.pk", "gov.pk", "edu.pk",
    "com.bd", "org.bd", "gov.bd", "edu.bd",
    "com.ng", "org.ng", "gov.ng", "edu.ng",
    "co.kr", "or.kr", "go.kr", "ac.kr",
    "co.id", "or.id", "go.id", "ac.id",
    "com.my", "org.my", "gov.my", "edu.my",
    "com.ph", "org.ph", "gov.ph", "edu.ph",
    "com.ua", "org.ua", "gov.ua",
    "com.ar", "org.ar", "gov.ar",
    "co.il", "org.il", "gov.il", "ac.il",
    "eu.org", "us.org", "uk.com", "de.com", "ru.com", "gb.net",
})

# High-trust exact registrable domains (only exact matches get trusted status!)
TRUSTED_DOMAINS = frozenset({
    "google.com", "google.co.in", "google.co.uk", "youtube.com", "gmail.com", "googleapis.com",
    "microsoft.com", "live.com", "outlook.com", "office.com", "office365.com", "microsoftonline.com",
    "azure.com", "github.com", "githubusercontent.com", "gitlab.com", "stackoverflow.com",
    "apple.com", "icloud.com", "amazon.com", "amazon.in", "amazon.co.uk", "aws.amazon.com",
    "paypal.com", "stripe.com", "visa.com", "mastercard.com",
    "facebook.com", "fb.com", "instagram.com", "whatsapp.com", "meta.com",
    "twitter.com", "x.com", "linkedin.com", "reddit.com", "discord.com", "telegram.org",
    "netflix.com", "spotify.com", "adobe.com", "dropbox.com", "slack.com", "zoom.us",
    "yahoo.com", "bing.com", "duckduckgo.com", "wikipedia.org", "wikimedia.org", "mozilla.org",
    "python.org", "pypi.org", "npmjs.com", "cloudflare.com", "digitalocean.com",
    "bbc.com", "bbc.co.uk", "cnn.com", "nytimes.com", "reuters.com", "theguardian.com",
    "chase.com", "bankofamerica.com", "wellsfargo.com", "citibank.com", "citi.com", "capitalone.com",
    "hsbc.com", "barclays.co.uk", "americanexpress.com", "coinbase.com", "binance.com",
    "ebay.com", "walmart.com", "target.com", "bestbuy.com", "shopify.com", "etsy.com",
    "fedex.com", "ups.com", "dhl.com", "usps.com", "irs.gov", "usa.gov",
    "onlinesbi.sbi", "sbi.co.in", "hdfcbank.com", "icicibank.com", "axisbank.com", "kotak.com",
    "pnbindia.in", "bankofbaroda.in", "paytm.com", "phonepe.com", "razorpay.com", "npci.org.in",
    "gov.in", "nic.in", "uidai.gov.in", "incometax.gov.in", "irctc.co.in", "flipkart.com",
    "openai.com", "anthropic.com", "huggingface.co", "kaggle.com", "uci.edu", "mit.edu", "stanford.edu",
})

# Brands commonly impersonated in phishing URLs -> list of canonical registrable domains
PROTECTED_BRANDS: Dict[str, List[str]] = {
    "paypal": ["paypal.com"],
    "google": ["google.com", "google.co.in", "google.co.uk", "googleapis.com"],
    "gmail": ["gmail.com", "google.com"],
    "youtube": ["youtube.com"],
    "microsoft": ["microsoft.com", "microsoftonline.com", "live.com", "outlook.com", "office.com", "office365.com"],
    "office365": ["office365.com", "office.com", "microsoft.com"],
    "outlook": ["outlook.com", "live.com", "microsoft.com"],
    "onedrive": ["onedrive.com", "live.com", "microsoft.com"],
    "sharepoint": ["sharepoint.com", "microsoft.com"],
    "apple": ["apple.com", "icloud.com"],
    "icloud": ["icloud.com", "apple.com"],
    "amazon": ["amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "amazon.ca"],
    "netflix": ["netflix.com"],
    "facebook": ["facebook.com", "fb.com"],
    "fb": ["fb.com", "facebook.com"],
    "instagram": ["instagram.com"],
    "whatsapp": ["whatsapp.com"],
    "linkedin": ["linkedin.com"],
    "twitter": ["twitter.com", "x.com"],
    "telegram": ["telegram.org"],
    "discord": ["discord.com"],
    "chase": ["chase.com"],
    "bankofamerica": ["bankofamerica.com"],
    "wellsfargo": ["wellsfargo.com"],
    "citibank": ["citibank.com", "citi.com"],
    "capitalone": ["capitalone.com"],
    "hsbc": ["hsbc.com"],
    "barclays": ["barclays.co.uk", "barclays.com"],
    "amex": ["americanexpress.com"],
    "coinbase": ["coinbase.com"],
    "binance": ["binance.com"],
    "metamask": ["metamask.io"],
    "blockchain": ["blockchain.com"],
    "dropbox": ["dropbox.com"],
    "docusign": ["docusign.com", "docusign.net"],
    "adobe": ["adobe.com"],
    "spotify": ["spotify.com"],
    "steam": ["steampowered.com", "steamcommunity.com"],
    "roblox": ["roblox.com"],
    "ebay": ["ebay.com"],
    "walmart": ["walmart.com"],
    "fedex": ["fedex.com"],
    "ups": ["ups.com"],
    "dhl": ["dhl.com"],
    "usps": ["usps.com"],
    "irs": ["irs.gov"],
    "yahoo": ["yahoo.com"],
    "zoom": ["zoom.us"],
    "slack": ["slack.com"],
    "github": ["github.com"],
    "stripe": ["stripe.com"],
    "shopify": ["shopify.com"],
    "sbi": ["sbi.co.in", "onlinesbi.sbi"],
    "onlinesbi": ["onlinesbi.sbi", "sbi.co.in"],
    "hdfc": ["hdfcbank.com"],
    "hdfcbank": ["hdfcbank.com"],
    "icici": ["icicibank.com"],
    "icicibank": ["icicibank.com"],
    "axisbank": ["axisbank.com"],
    "kotak": ["kotak.com"],
    "paytm": ["paytm.com"],
    "phonepe": ["phonepe.com"],
    "gpay": ["pay.google.com", "google.com"],
    "flipkart": ["flipkart.com"],
    "irctc": ["irctc.co.in"],
    "uidai": ["uidai.gov.in"],
    "aadhaar": ["uidai.gov.in"],
    "incometax": ["incometax.gov.in"],
}

# TLDs disproportionately abused in phishing campaigns
HIGH_RISK_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "icu", "vip", "work",
    "click", "link", "loan", "win", "bid", "racing", "stream", "download",
    "gq", "buzz", "monster", "rest", "surf", "quest", "beauty", "hair",
    "sbs", "cfd", "cyou", "cam", "support", "zip", "mov", "pw", "cc", "ru",
    "su", "fit", "gdn", "kim", "men", "party", "review", "science", "trade",
    "webcam", "date", "faith", "accountant", "cricket", "online", "site", "website",
    "space", "live", "store", "shop", "info", "pro", "fun", "mom", "autos", "bond",
})

CRITICAL_ABUSE_TLDS = frozenset({"tk", "ml", "ga", "cf", "gq", "zip", "mov", "cyou", "sbs", "cfd"})

# Common URL shorteners (hide the true destination!)
URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "rb.gy", "shorturl.at", "tiny.cc", "rebrand.ly",
    "cutt.ly", "s.id", "bl.ink", "lnkd.in", "db.tt", "qr.ae", "clck.ru",
    "trib.al", "v.gd", "tr.im", "shorte.st", "x.co", "t.ly",
})

# Legitimate free/cloud hosting platforms frequently abused for phishing pages
ABUSED_HOSTING_SUFFIXES = frozenset({
    "firebaseapp.com", "web.app", "weeblysite.com", "weebly.com", "wixsite.com",
    "000webhostapp.com", "blogspot.com", "sites.google.com", "netlify.app",
    "vercel.app", "pages.dev", "workers.dev", "github.io", "gitlab.io",
    "herokuapp.com", "glitch.me", "repl.co", "replit.app", "duckdns.org",
    "no-ip.org", "ddns.net", "ngrok.io", "ngrok-free.app", "trycloudflare.com",
    "serveo.net", "surge.sh", "mybluehost.me", "xsph.ru", "lima-city.de",
    "s3.amazonaws.com", "azurewebsites.net", "blob.core.windows.net",
    "ipfs.io", "cloudflare-ipfs.com", "tinyurl.com", "formspree.io",
    "pantheonsite.io", "qpoe.com", "duckdns.org", "backblazeb2.com",
    "appspot.com", "cloudfunctions.net", "r2.dev", "workers.dev",
})

# High-value phishing keywords
CREDENTIAL_KEYWORDS = frozenset({
    "login", "signin", "sign-in", "log-in", "logon", "auth", "authenticate",
    "password", "passwd", "passcode", "credential", "webscr", "sso", "oauth",
    "otp", "pin", "2fa", "mfa", "passkey", "recovery", "recover",
})

URGENCY_KEYWORDS = frozenset({
    "verify", "verification", "verified", "update", "confirm", "confirmation",
    "suspend", "suspended", "suspension", "restrict", "restriction", "restricted",
    "locked", "lockout", "disabled", "deactivate", "reactivate", "urgent",
    "immediately", "action", "alert", "security", "secure", "warning",
    "expire", "expired", "expiring", "limit", "limited", "unusual", "blocked",
    "case", "ticket", "notice", "claim", "reward", "prize", "bonus", "gift",
    "refund", "rebate", "kyc", "pan-update", "aadhar", "compliance",
})

FINANCIAL_KEYWORDS = frozenset({
    "bank", "banking", "account", "acct", "wallet", "crypto", "bitcoin", "btc",
    "eth", "usdt", "payment", "pay", "invoice", "billing", "bill", "checkout",
    "card", "credit", "debit", "upi", "neft", "imps", "wire", "transfer", "tax",
    "refund", "treasury", "seed", "mnemonic", "airdrop",
})

# Common leetspeak substitutions used in typosquatting
LEET_MAP = str.maketrans({
    "0": "o", "1": "l", "3": "e", "4": "a", "5": "s",
    "7": "t", "8": "b", "9": "g", "@": "a", "$": "s",
})

# Dangerous executable / archive download extensions in URL path
RISKY_EXTENSIONS = (
    ".exe", ".scr", ".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".jar",
    ".msi", ".apk", ".dmg", ".iso", ".zip", ".rar", ".7z", ".hta", ".lnk",
)

# Common TLD legitimacy priors (approximate based on PhiUSIIL/global prevalence)
TLD_LEGIT_PRIOR = {
    "com": 0.52, "org": 0.14, "edu": 0.18, "gov": 0.20, "net": 0.06,
    "de": 0.08, "uk": 0.07, "co.uk": 0.09, "jp": 0.05, "fr": 0.05,
    "au": 0.06, "ca": 0.06, "nl": 0.05, "in": 0.05, "co.in": 0.06,
    "gov.in": 0.20, "edu.in": 0.18, "io": 0.04, "ch": 0.05, "se": 0.05,
    "it": 0.04, "es": 0.04, "eu": 0.04, "pl": 0.04, "br": 0.03,
    "ru": 0.01, "tk": 0.001, "ml": 0.001, "ga": 0.001, "cf": 0.001,
    "gq": 0.001, "xyz": 0.005, "top": 0.005, "club": 0.005, "icu": 0.003,
    "cyou": 0.002, "sbs": 0.002, "cfd": 0.002, "zip": 0.002, "mov": 0.002,
}

# Message-level social-engineering / scam patterns
SCAM_MESSAGE_PATTERNS = [
    (r"\b(urgent|immediately|right now|within \d+\s*(hours?|hrs?|minutes?|mins?)|act now|expires? today|final notice)\b",
     "Creates false urgency to rush you into clicking without checking"),
    (r"\b(account (has been |will be )?(suspended|locked|blocked|restricted|closed|disabled|deactivated))\b",
     "Threatens account suspension or lockout"),
    (r"\b(verify your (account|identity|email|password|kyc|card|bank)|confirm your details)\b",
     "Asks you to verify sensitive account or KYC information"),
    (r"\b(otp|one[- ]time password|cvv|pin|seed phrase|recovery phrase|password)\b",
     "Mentions sensitive credentials (OTP/PIN/password/seed phrase)"),
    (r"\b(won|winner|lottery|jackpot|free gift|claim (your )?(prize|reward|bonus|refund|cashback))\b",
     "Promises unexpected prizes, rewards, or refunds"),
    (r"\b(unusual (activity|sign[- ]?in|login)|unauthorized (access|transaction|attempt))\b",
     "Claims suspicious login or payment activity"),
    (r"\b(kyc (pending|expired|update)|electricity (bill|disconnect)|pan card|aadhaa?r)\b",
     "Uses common KYC, tax, or utility-disconnection scam wording"),
    (r"\b(parcel|package|delivery (failed|held|pending)|customs fee)\b",
     "Uses common fake courier/delivery fee lure"),
]


# ─────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────

@dataclass
class Finding:
    severity: str       # "CRITICAL", "HIGH", "MEDIUM", "LOW", "PASS"
    category: str
    title: str
    detail: str
    weight: int         # Positive adds risk; negative reduces risk


@dataclass
class URLAnalysisResult:
    original_input: str
    normalized_url: str
    defanged_url: str
    scheme: str
    subdomain: str
    registered_domain: str
    hostname: str
    tld: str
    port: Optional[int]
    path: str
    query: str
    fragment: str
    risk_score: int                   # 0 (safest) to 100 (most dangerous)
    safety_score: int                 # 100 - risk_score
    verdict: str                      # "Safe", "Caution", "High Risk", "Critical Phishing"
    verdict_level: str                # "safe", "warn", "danger", "critical"
    is_phishing: bool                 # True if risk_score >= 50
    confidence: float                 # 0.0 to 1.0
    is_trusted_domain: bool
    impersonated_brand: Optional[str]
    advice: List[str]
    category_scores: Dict[str, int]   # Category -> 0..100 risk
    findings: List[Finding] = field(default_factory=list)
    lexical_features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["findings"] = [asdict(f) for f in self.findings]
        return d


# ─────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────

def defang_url(url: str) -> str:
    """Make a URL non-clickable for safe sharing with IT/security teams."""
    if not url:
        return ""
    s = url.strip()
    s = re.sub(r"^https://", "hxxps://", s, flags=re.IGNORECASE)
    s = re.sub(r"^http://", "hxxp://", s, flags=re.IGNORECASE)
    # Replace dots inside authority only
    parts = s.split("/", 3)
    if len(parts) >= 3:
        parts[2] = parts[2].replace(".", "[.]")
        s = "/".join(parts)
    else:
        s = s.replace(".", "[.]")
    return s


def refang_url(url: str) -> str:
    """Restore defanged URLs (e.g. hxxps://evil[.]com) for analysis."""
    s = url.strip()
    s = re.sub(r"^hxxps://", "https://", s, flags=re.IGNORECASE)
    s = re.sub(r"^hxxp://", "http://", s, flags=re.IGNORECASE)
    s = re.sub(r"^h__ps://", "https://", s, flags=re.IGNORECASE)
    s = re.sub(r"^h__p://", "http://", s, flags=re.IGNORECASE)
    s = s.replace("[.]", ".").replace("(.)", ".").replace("{.}", ".")
    s = s.replace("[:]", ":").replace("[/]", "/").replace("[@]", "@")
    return s


def normalize_url(raw_url: str) -> Tuple[str, bool]:
    """
    Normalize arbitrary user input into a parseable URL.
    Returns (normalized_url, had_explicit_scheme).
    """
    s = refang_url(raw_url).strip()
    # Strip surrounding angle brackets / quotes / trailing punctuation
    s = s.strip("<>\"'` ")
    s = s.rstrip(").,;!?")
    if not s:
        return "", False
    # Collapse internal whitespace if accidentally copied across lines
    if " " in s and not s.lower().startswith("javascript:"):
        s = s.split()[0]

    # Check special dangerous schemes
    low = s.lower()
    if low.startswith(("javascript:", "data:", "vbscript:", "file:", "blob:")):
        return s, True

    has_scheme = bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s))
    if has_scheme:
        return s, True
    if s.startswith("//"):
        return "http:" + s, False
    return "http://" + s, False


def _is_ip_address(host: str) -> Tuple[bool, str]:
    """Detect IPv4, IPv6, decimal-integer, hex, or octal obfuscated IPs."""
    if not host:
        return False, ""
    h = host.strip("[]")
    # Standard IPv4 / IPv6
    try:
        ip = ipaddress.ip_address(h)
        return True, f"IPv{ip.version}"
    except ValueError:
        pass
    # Pure decimal IPv4 (e.g. http://3232235777/login)
    if re.fullmatch(r"\d{7,10}", h):
        try:
            val = int(h)
            if 0 <= val <= 0xFFFFFFFF:
                return True, "Decimal-encoded IPv4"
        except ValueError:
            pass
    # Hex / octal dotted IPv4 (e.g. 0xc0.0xa8.0x01.0x01)
    if re.fullmatch(r"(0x[0-9a-fA-F]+|0[0-7]*|\d+)(\.(0x[0-9a-fA-F]+|0[0-7]*|\d+)){3}", h):
        if any(seg.startswith(("0x", "0X")) or (len(seg) > 1 and seg.startswith("0")) for seg in h.split(".")):
            return True, "Hex/Octal-encoded IPv4"
    return False, ""


def split_domain(hostname: str) -> Tuple[str, str, str]:
    """
    Split hostname into (subdomain, registered_domain, tld).
    Example:
      'login.paypal.com.evil.co.uk' -> ('login.paypal.com', 'evil.co.uk', 'co.uk')
      'www.google.com'              -> ('www', 'google.com', 'com')
      '192.168.1.1'                 -> ('', '192.168.1.1', '')
    """
    h = (hostname or "").lower().strip(".")
    if not h:
        return "", "", ""
    is_ip, _ = _is_ip_address(h)
    if is_ip or "." not in h:
        return "", h, ""

    parts = h.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTIPART_SUFFIXES:
        tld = ".".join(parts[-2:])
        reg = ".".join(parts[-3:])
        sub = ".".join(parts[:-3])
    else:
        tld = parts[-1]
        reg = ".".join(parts[-2:])
        sub = ".".join(parts[:-2])
    return sub, reg, tld


def shannon_entropy(s: str) -> float:
    """Calculate Shannon entropy (bits per character)."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _char_continuation_rate(s: str) -> float:
    """Approximate PhiUSIIL CharContinuationRate: max contiguous run fraction."""
    if not s:
        return 0.0
    max_alpha = max((len(m) for m in re.findall(r"[a-zA-Z]+", s)), default=0)
    max_digit = max((len(m) for m in re.findall(r"\d+", s)), default=0)
    max_spec = max((len(m) for m in re.findall(r"[^a-zA-Z0-9]+", s)), default=0)
    return min(1.0, (max_alpha + max_digit + max_spec) / max(1, len(s)))


def _levenshtein(a: str, b: str) -> int:
    """Standard Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _has_mixed_scripts(s: str) -> bool:
    """Detect non-ASCII characters (potential IDN homograph attack)."""
    return any(ord(ch) > 127 for ch in s)


def _detect_brand_impersonation(
    subdomain: str, reg_domain: str, path_query: str
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    Detect if a URL impersonates a known brand without belonging to that brand.
    Returns (brand_name, severity, explanation) or (None, None, None).
    """
    sld = reg_domain.split(".")[0] if reg_domain else ""
    sld_leet = sld.translate(LEET_MAP)
    sub_low = subdomain.lower()
    sub_leet = sub_low.translate(LEET_MAP)
    pq_low = path_query.lower()

    # Handle visual homoglyphs common in ASCII typosquatting
    sld_norm = sld_leet.replace("rn", "m").replace("vv", "w").replace("cl", "d")
    sub_norm = sub_leet.replace("rn", "m").replace("vv", "w").replace("cl", "d")

    for brand, legit_domains in PROTECTED_BRANDS.items():
        if reg_domain in legit_domains:
            return None, None, None

        # Skip ultra-short brands for fuzzy/substring noise unless exact token
        short_brand = len(brand) <= 3

        # 1. Brand appears as a full domain/subdomain label (e.g. paypal.com.evil.xyz or login.paypal.evil.com)
        sub_tokens = [t for t in re.split(r"[^a-z0-9]+", sub_low) if t]
        sld_tokens = [t for t in re.split(r"[^a-z0-9]+", sld) if t]
        if brand in sub_tokens or (not short_brand and brand in sub_norm and any(brand in t for t in re.split(r"[^a-z0-9]+", sub_norm))):
            return (
                brand.title(),
                "CRITICAL",
                f"Uses '{brand}' inside the subdomain while actually hosted on '{reg_domain}'. Classic brand-spoofing trick!",
            )

        # 2. Brand appears in the registered domain name itself (e.g. secure-login-paypal.com, paypa1-update.xyz)
        if not short_brand:
            if brand in sld_tokens or (len(brand) >= 5 and brand in sld):
                return (
                    brand.title(),
                    "CRITICAL",
                    f"Embeds '{brand}' in an unofficial domain '{reg_domain}'. Official site uses {', '.join(legit_domains)}.",
                )
            if len(brand) >= 5 and (brand in sld_leet or brand in sld_norm) and brand not in sld:
                return (
                    brand.title(),
                    "CRITICAL",
                    f"Uses look-alike characters (e.g., 1/l, 0/o, rn/m) in '{reg_domain}' to mimic '{brand}'.",
                )
        else:
            # For short brands like 'sbi', 'irs', 'ups', 'dhl', 'fb' require exact hyphenated/token match
            if brand in sld_tokens and len(sld_tokens) >= 2:
                return (
                    brand.upper(),
                    "HIGH",
                    f"Uses '{brand.upper()}' in an unofficial multi-word domain '{reg_domain}'. Official site: {', '.join(legit_domains)}.",
                )

        # 3. Edit-distance typosquatting against the main SLD (e.g. paypa1, g00gle, arnazon, microsft)
        if len(brand) >= 5:
            sld_compact = sld.replace("-", "")
            dist_raw = _levenshtein(sld_compact, brand)
            dist_norm = _levenshtein(sld_norm.replace("-", ""), brand)
            if 0 < dist_raw <= (2 if len(brand) >= 7 else 1):
                return (
                    brand.title(),
                    "CRITICAL",
                    f"Domain '{reg_domain}' is only {dist_raw} character(s) away from '{brand}' — strong typosquatting indicator.",
                )
            if dist_norm == 0 and sld_compact != brand:
                return (
                    brand.title(),
                    "CRITICAL",
                    f"Domain '{reg_domain}' visually mimics '{brand}' using substitute characters.",
                )

        # 4. Brand in path/query alongside login/verify words on an unrelated domain
        if not short_brand and len(brand) >= 5 and re.search(rf"(^|[^a-z0-9]){re.escape(brand)}([^a-z0-9]|$)", pq_low):
            has_cred = any(k in pq_low for k in ("login", "signin", "verify", "update", "password", "auth", "kyc", "account", "secure"))
            if has_cred:
                return (
                    brand.title(),
                    "HIGH",
                    f"Mentions '{brand}' along with login/verification terms in the link path, but the website is '{reg_domain}'.",
                )

    return None, None, None


# ─────────────────────────────────────────────────────────────
# Message / Text URL Extraction & Scam Cue Detection
# ─────────────────────────────────────────────────────────────

_URL_EXTRACT_RE = re.compile(
    r"""(?ix)
    \b(?:hxxps?|https?)://(?:\[\.\]|\(\.\)|\{.\}|\[/\]|\[:\]|\[@\]|[^\s<>"'\)\[\]])+
    |
    (?<![@\w.-])\bwww\.(?:\[\.\]|\(\.\)|[^\s<>"'\)\[\]])+(?:\[\.\]|\(\.\)|\.)(?:\[\.\]|\(\.\)|[^\s<>"'\)\[\]])+
    |
    (?<![@\w.-])\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\[\.\]|\(\.\)|\.))+
    (?:com|org|net|edu|gov|io|co|uk|in|de|ru|info|biz|xyz|top|tk|ml|ga|cf|gq|club|vip|icu|site|online|shop|app|dev|link|click|me|tv|cc|pw|ly|gd|cyou|sbs|cfd|zip|mov|ai|us|ca|au|fr|jp|br|cn|eu)
    (?::\d{2,5})?(?:/(?:\[\.\]|\(\.\)|[^\s<>"'\)\[\]])*)?
    """
)


def extract_urls_from_text(text: str) -> List[str]:
    """Extract unique URLs (including defanged ones) from free-form text/SMS/email."""
    if not text:
        return []
    seen = set()
    urls = []
    for match in _URL_EXTRACT_RE.finditer(text):
        start = match.start()
        m = match.group(0)
        # Skip email domain part when preceded by '@'
        if start > 0 and text[start - 1] == "@":
            continue
        cleaned = re.sub(r"[.,;:!?)\]>\"']+$", "", m)
        if "@" in cleaned and not cleaned.lower().startswith(("http://", "https://", "hxxp://", "hxxps://")):
            continue
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            urls.append(cleaned)
    return urls


def analyze_message_cues(text: str) -> List[Tuple[str, str]]:
    """Return list of (matched_snippet, explanation) social-engineering cues in a message."""
    if not text:
        return []
    cues = []
    for pattern, explanation in SCAM_MESSAGE_PATTERNS:
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            cues.append((m.group(0), explanation))
    return cues


# ─────────────────────────────────────────────────────────────
# Core Feature Extraction & Scoring Engine
# ─────────────────────────────────────────────────────────────

def analyze_url(raw_url: str) -> URLAnalysisResult:
    """
    Perform comprehensive, offline-safe phishing analysis on any URL string.
    """
    original = (raw_url or "").strip()
    normalized, had_scheme = normalize_url(original)

    if not normalized:
        return URLAnalysisResult(
            original_input=original,
            normalized_url="",
            defanged_url="",
            scheme="",
            subdomain="",
            registered_domain="",
            hostname="",
            tld="",
            port=None,
            path="",
            query="",
            fragment="",
            risk_score=0,
            safety_score=100,
            verdict="Invalid Input",
            verdict_level="warn",
            is_phishing=False,
            confidence=0.0,
            is_trusted_domain=False,
            impersonated_brand=None,
            advice=["Please paste a valid website link (for example, https://example.com)."],
            category_scores={},
            findings=[],
            lexical_features={},
        )

    low_norm = normalized.lower()
    findings: List[Finding] = []
    cat_risk: Dict[str, int] = {
        "Protocol & Transport": 0,
        "Domain & Reputation": 0,
        "Brand Impersonation": 0,
        "Obfuscation & Encoding": 0,
        "Lexical Structure": 0,
        "Suspicious Keywords": 0,
    }

    def add_finding(severity: str, category: str, title: str, detail: str, weight: int):
        findings.append(Finding(severity=severity, category=category, title=title, detail=detail, weight=weight))
        if category in cat_risk:
            cat_risk[category] = max(0, min(100, cat_risk[category] + weight))

    # Special dangerous URI schemes (javascript:, data:, vbscript:, file:)
    if low_norm.startswith(("javascript:", "data:", "vbscript:")):
        scheme_name = low_norm.split(":", 1)[0]
        add_finding(
            "CRITICAL",
            "Protocol & Transport",
            f"Dangerous '{scheme_name}:' URI scheme",
            f"Links starting with '{scheme_name}:' can execute hidden scripts or spoof fake login pages directly inside your browser.",
            95,
        )
        return URLAnalysisResult(
            original_input=original,
            normalized_url=normalized,
            defanged_url=defang_url(normalized),
            scheme=scheme_name,
            subdomain="",
            registered_domain="",
            hostname="",
            tld="",
            port=None,
            path=normalized[len(scheme_name) + 1:],
            query="",
            fragment="",
            risk_score=98,
            safety_score=2,
            verdict="Critical Phishing / Malicious",
            verdict_level="critical",
            is_phishing=True,
            confidence=0.98,
            is_trusted_domain=False,
            impersonated_brand=None,
            advice=[
                "Do NOT open or paste this link into your browser address bar.",
                "Delete the message and report it as malicious/phishing.",
            ],
            category_scores=cat_risk,
            findings=findings,
            lexical_features={"URLLength": float(len(normalized)), "IsHTTPS": 0.0, "HasObfuscation": 1.0},
        )

    # Parse URL components
    parsed = urlparse(normalized)
    scheme = (parsed.scheme or "http").lower()
    raw_netloc = parsed.netloc
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
        add_finding(
            "HIGH",
            "Obfuscation & Encoding",
            "Malformed port in URL",
            "The URL contains an invalid port number, often used to confuse security scanners.",
            25,
        )

    # Guard against empty host (e.g. "just-some-text")
    if not hostname or ("." not in hostname and not _is_ip_address(hostname)[0] and hostname != "localhost"):
        add_finding(
            "MEDIUM",
            "Domain & Reputation",
            "Unusual or incomplete domain",
            f"'{original}' does not look like a standard public website address.",
            30,
        )

    subdomain, reg_domain, tld = split_domain(hostname)
    is_ip, ip_kind = _is_ip_address(hostname)
    is_trusted = reg_domain in TRUSTED_DOMAINS and "@" not in raw_netloc and not is_ip
    decoded_url = unquote(normalized)
    path_query = f"{unquote(path)}?{unquote(query)}" if query else unquote(path)
    full_low = decoded_url.lower()

    # Exact URL-level lexical metrics (compatible with PhiUSIIL naming)
    url_len = len(normalized)
    dom_len = len(hostname)
    tld_len = len(tld)
    no_subdomains = len([p for p in subdomain.split(".") if p]) if subdomain else 0
    pct_encoded = re.findall(r"%[0-9a-fA-F]{2}", normalized)
    obf_chars = len(pct_encoded) + (1 if "@" in raw_netloc else 0) + (1 if "xn--" in hostname else 0)
    has_obf = 1 if (obf_chars > 0 or normalized.count("//") > 1 or re.search(r"\\+", normalized)) else 0
    n_letters = sum(c.isalpha() for c in normalized)
    n_digits = sum(c.isdigit() for c in normalized)
    n_equals = normalized.count("=")
    n_qmark = normalized.count("?")
    n_amp = normalized.count("&")
    n_hyphens_dom = hostname.count("-")
    n_special = sum(not c.isalnum() for c in normalized)
    n_other_special = max(0, n_special - n_equals - n_qmark - n_amp)
    is_https = 1 if scheme == "https" else 0
    url_entropy = shannon_entropy(normalized)
    dom_entropy = shannon_entropy(reg_domain.split(".")[0] if reg_domain else hostname)
    char_cont = _char_continuation_rate(normalized)
    tld_prior = TLD_LEGIT_PRIOR.get(tld, 0.02 if tld else 0.0)

    lexical_features: Dict[str, float] = {
        "URLLength": float(url_len),
        "DomainLength": float(dom_len),
        "IsDomainIP": float(1 if is_ip else 0),
        "CharContinuationRate": round(char_cont, 4),
        "TLDLegitimateProb": round(tld_prior, 4),
        "TLDLength": float(tld_len),
        "NoOfSubDomain": float(no_subdomains),
        "HasObfuscation": float(has_obf),
        "NoOfObfuscatedChar": float(obf_chars),
        "ObfuscationRatio": round(obf_chars / max(1, url_len), 4),
        "NoOfLettersInURL": float(n_letters),
        "LetterRatioInURL": round(n_letters / max(1, url_len), 4),
        "NoOfDegitsInURL": float(n_digits),
        "DegitRatioInURL": round(n_digits / max(1, url_len), 4),
        "NoOfEqualsInURL": float(n_equals),
        "NoOfQMarkInURL": float(n_qmark),
        "NoOfAmpersandInURL": float(n_amp),
        "NoOfOtherSpecialCharsInURL": float(n_other_special),
        "SpacialCharRatioInURL": round(n_special / max(1, url_len), 4),
        "IsHTTPS": float(is_https),
        "URLEntropy": round(url_entropy, 3),
        "DomainEntropy": round(dom_entropy, 3),
        "DomainHyphens": float(n_hyphens_dom),
        "PathDepth": float(len([seg for seg in path.split("/") if seg])),
    }

    # ── 1. Protocol & Transport Checks ────────────────────────
    if is_https:
        add_finding("PASS", "Protocol & Transport", "Uses HTTPS encryption",
                    "The connection uses HTTPS. Note: scammers can also get free HTTPS certificates, so always check the domain name too.", 0)
    else:
        if had_scheme:
            add_finding("MEDIUM", "Protocol & Transport", "Unencrypted HTTP connection",
                        "This link uses plain HTTP instead of HTTPS. Never enter passwords, card details, or personal info on an HTTP page.", 18)
        else:
            # Bare domain pasted without scheme — slight caution only
            add_finding("LOW", "Protocol & Transport", "No protocol specified (assumed HTTP)",
                        "No https:// prefix was provided. Prefer opening sites over HTTPS directly.", 5)

    if port is not None and port not in (80, 443):
        add_finding("HIGH", "Protocol & Transport", f"Non-standard port (:{port})",
                    f"Legitimate consumer websites almost never ask you to visit port :{port}. Phishing kits often run on custom ports.", 24)

    # ── 2. Obfuscation & Deception Checks ─────────────────────
    if "@" in raw_netloc:
        add_finding("CRITICAL", "Obfuscation & Encoding", "Contains '@' credential trick",
                    "Everything before '@' in a URL is ignored as a username by browsers! Attackers put a trusted name before '@' to hide the real site after it.", 48)

    if "xn--" in hostname or _has_mixed_scripts(hostname):
        add_finding("CRITICAL", "Obfuscation & Encoding", "Internationalized / Punycode look-alike domain",
                    f"Hostname '{hostname}' uses punycode ('xn--') or non-ASCII characters that can disguise fake letters (homograph attack).", 42)

    if len(pct_encoded) >= 3:
        add_finding("HIGH", "Obfuscation & Encoding", f"Heavy URL percent-encoding ({len(pct_encoded)} sequences)",
                    "Excessive %XX encoding is commonly used to hide phishing keywords or redirect targets.", 22)
    elif len(pct_encoded) >= 1 and any(k in path_query.lower() for k in ("login", "http", "redirect", "url=", "next=")):
        add_finding("MEDIUM", "Obfuscation & Encoding", "Encoded characters with redirect/login pattern",
                    "Percent-encoded characters appear alongside redirect or login parameters.", 12)

    if "//" in (path + query):
        add_finding("MEDIUM", "Obfuscation & Encoding", "Embedded double slash ('//') redirect",
                    "A '//' inside the path or query string often signals an open redirect to another malicious website.", 16)

    if "\\" in normalized:
        add_finding("HIGH", "Obfuscation & Encoding", "Contains backslash ('\\') trick",
                    "Backslashes are used to exploit parser differences between security tools and web browsers.", 25)

    # Open redirect parameter check
    if re.search(r"[?&](redirect|redir|url|next|return|dest|destination|goto|target|continue|out)=https?(%3a|:)", normalized, re.I):
        add_finding("HIGH", "Obfuscation & Encoding", "Redirects to another external URL",
                    "This link embeds a second web address inside its parameters — a common technique to bounce victims off a trusted domain.", 24)

    # ── 3. Domain & Reputation Checks ─────────────────────────
    if is_ip:
        add_finding("CRITICAL", "Domain & Reputation", f"Uses raw IP address ({ip_kind})",
                    f"Legitimate banks and services use domain names, not raw IP addresses like '{hostname}'.", 42)

    if is_trusted:
        add_finding("PASS", "Domain & Reputation", f"Verified well-known domain ({reg_domain})",
                    f"The registrable domain '{reg_domain}' matches a major established website. Always verify there are no unexpected redirects.", -25)

    # URL shortener
    if reg_domain in URL_SHORTENERS or hostname in URL_SHORTENERS:
        add_finding("HIGH", "Domain & Reputation", f"Shortened URL hides true destination ({reg_domain})",
                    "Link shorteners mask the real website address. Do not enter sensitive info after clicking a shortened link unless you verify where it leads.", 30)

    # Abused free hosting platforms
    is_abused_host = any(hostname.endswith("." + s) or hostname == s for s in ABUSED_HOSTING_SUFFIXES)
    if is_abused_host:
        has_sens = any(k in full_low for k in CREDENTIAL_KEYWORDS | URGENCY_KEYWORDS | FINANCIAL_KEYWORDS)
        if has_sens:
            add_finding("CRITICAL", "Domain & Reputation", f"Free hosting platform with login/scam signals ({reg_domain})",
                        f"Attackers frequently host fake login pages on free services like '{reg_domain}' to borrow their HTTPS padlock and bypass filters.", 38)
        else:
            add_finding("MEDIUM", "Domain & Reputation", f"Hosted on free/shared subdomain platform ({reg_domain})",
                        "Free hosting platforms host both legitimate projects and phishing pages. Verify the sender before entering any data.", 18)

    # Risky TLD
    if tld in CRITICAL_ABUSE_TLDS:
        add_finding("HIGH", "Domain & Reputation", f"Very high-risk top-level domain (.{tld})",
                    f"The '.{tld}' extension is heavily abused in disposable phishing campaigns.", 28)
    elif tld in HIGH_RISK_TLDS:
        add_finding("MEDIUM", "Domain & Reputation", f"Commonly abused top-level domain (.{tld})",
                    f"The '.{tld}' domain extension appears disproportionately in spam and phishing links.", 16)

    # ── 4. Brand Impersonation / Typosquatting ────────────────
    impersonated_brand, brand_sev, brand_detail = _detect_brand_impersonation(subdomain, reg_domain, path_query)
    if impersonated_brand and brand_sev and brand_detail:
        weight = 48 if brand_sev == "CRITICAL" else 30
        add_finding(brand_sev, "Brand Impersonation",
                    f"Possible {impersonated_brand} impersonation",
                    brand_detail, weight)

    # ── 5. Lexical & Structural Checks ────────────────────────
    if url_len >= 120:
        add_finding("HIGH", "Lexical Structure", f"Very long URL ({url_len} characters)",
                    "Unusually long links are often designed to hide the real domain name on mobile screens or stuff tracking tokens.", 20)
    elif url_len >= 75:
        add_finding("MEDIUM", "Lexical Structure", f"Long URL ({url_len} characters)",
                    "Moderately long URL — inspect the domain carefully before trusting it.", 10)

    if no_subdomains >= 4:
        add_finding("HIGH", "Lexical Structure", f"Excessive subdomains ({no_subdomains})",
                    "Stacking many subdomains pushes the real website name out of view on phones and browsers.", 24)
    elif no_subdomains == 3 and not is_trusted:
        add_finding("MEDIUM", "Lexical Structure", f"Multiple nested subdomains ({no_subdomains})",
                    "Multiple subdomains can be used to bury the actual registered domain.", 12)

    if n_hyphens_dom >= 3:
        add_finding("HIGH", "Lexical Structure", f"Many hyphens in domain ({n_hyphens_dom})",
                    "Legitimate sites rarely use 3 or more hyphens in the hostname. Phishing domains often string words together with hyphens (e.g. secure-bank-login-verify.com).", 20)
    elif n_hyphens_dom == 2 and not is_trusted:
        add_finding("LOW", "Lexical Structure", "Multiple hyphens in domain (2)",
                    "Two hyphens in a hostname are slightly more common in newly registered or scam domains.", 8)

    sld = reg_domain.split(".")[0] if reg_domain else ""
    if not is_ip and not is_trusted and len(sld) >= 6:
        digit_count_sld = sum(c.isdigit() for c in sld)
        if digit_count_sld >= 4 or (digit_count_sld / max(1, len(sld)) >= 0.4):
            add_finding("HIGH", "Lexical Structure", "Random/numeric-heavy domain name",
                        f"The domain name '{sld}' contains an unusual mix of digits ({digit_count_sld}), suggesting an auto-generated phishing domain.", 20)
        elif dom_entropy >= 3.85 and len(sld) >= 10:
            add_finding("MEDIUM", "Lexical Structure", f"High randomness in domain name (entropy {dom_entropy:.2f})",
                        "Auto-generated or obfuscated domains tend to have high character entropy and look like gibberish.", 16)

    # Check high-entropy gibberish subdomain (e.g. hidok4f8zl.firebaseapp.com)
    if subdomain and not is_trusted:
        sub_labels = [lbl for lbl in subdomain.split(".") if lbl and lbl != "www"]
        for lbl in sub_labels:
            has_digits = sum(c.isdigit() for c in lbl)
            if len(lbl) >= 8 and has_digits >= 2 and shannon_entropy(lbl) >= 3.1:
                add_finding("MEDIUM", "Lexical Structure", f"Auto-generated looking subdomain ('{lbl}')",
                            "Subdomains combining random letters and numbers are typical of disposable phishing deployments.", 16)
                break

    # Excessive query params
    if n_equals >= 4 or n_amp >= 4:
        add_finding("LOW", "Lexical Structure", f"Complex query string ({n_equals} parameters)",
                    "Long chains of tracking or session parameters can conceal malicious payloads or victim identifiers.", 10)

    # Double file extension or risky download
    path_low = path.lower()
    if re.search(r"\.(pdf|doc|docx|xls|xlsx|jpg|png|txt|zip)\.(exe|scr|bat|cmd|js|vbs|ps1|apk|hta)$", path_low):
        add_finding("CRITICAL", "Lexical Structure", "Deceptive double file extension",
                    "The link disguises an executable program as a harmless document or image!", 58)
    elif path_low.endswith(RISKY_EXTENSIONS) and not is_trusted:
        add_finding("HIGH", "Lexical Structure", "Links directly to downloadable archive/program",
                    "Downloading executable files (.exe, .apk, .zip, etc.) from unfamiliar links can install malware.", 28)

    # Suspicious malformed path segment like "/=/"" or "/&/"
    if re.search(r"/[=&?]+/", path):
        add_finding("MEDIUM", "Obfuscation & Encoding", "Unusual symbol-only path segment",
                    "Path contains bare symbols like '/=/', often seen in cloaked phishing redirectors or tracker traps.", 18)

    # Random mixed-alphanumeric path tokens (common in disposable phishing drop links)
    if not is_trusted:
        path_segs = [s for s in path.split("/") if len(s) >= 6]
        rand_segs = [
            s for s in path_segs
            if re.fullmatch(r"[a-z0-9]+", s.lower())
            and any(c.isdigit() for c in s)
            and any(c.isalpha() for c in s)
            and shannon_entropy(s.lower()) >= 2.8
        ]
        if len(rand_segs) >= 2:
            add_finding("MEDIUM", "Lexical Structure", "Multiple random-looking path tokens",
                        f"Path contains obfuscated/auto-generated segments ({', '.join(rand_segs[:3])}), common in disposable phishing links.", 20)

    # Free hosting + long numeric subdomain (e.g. att-104164.weeblysite.com, dev-634536.pantheonsite.io)
    if is_abused_host and subdomain:
        if re.search(r"\d{5,}", subdomain):
            add_finding("MEDIUM", "Domain & Reputation", "Numeric ID on free hosting subdomain",
                        "Disposable phishing sites often use auto-numbered subdomains on free hosting providers.", 16)

    # ── 6. Suspicious Keywords Check ──────────────────────────
    tokens = set(re.findall(r"[a-z0-9]+", f"{hostname} {path_query}".lower()))
    matched_cred = sorted(tokens & CREDENTIAL_KEYWORDS)
    matched_urg = sorted(tokens & URGENCY_KEYWORDS)
    matched_fin = sorted(tokens & FINANCIAL_KEYWORDS)
    # Also catch hyphenated/concatenated forms inside domain/path
    joined_check = f"{hostname} {path_query}".lower()
    if "sign-in" in joined_check and "sign-in" not in matched_cred:
        matched_cred.append("sign-in")
    if "log-in" in joined_check and "log-in" not in matched_cred:
        matched_cred.append("log-in")

    total_kw = len(matched_cred) + len(matched_urg) + len(matched_fin)
    if not is_trusted:
        if matched_cred and (matched_urg or matched_fin):
            shown = ", ".join(sorted(set(matched_cred + matched_urg + matched_fin))[:6])
            add_finding("HIGH", "Suspicious Keywords", "Combination of login + urgency/financial keywords",
                        f"Found high-risk terms ({shown}) commonly used together in credential-harvesting phishing links.", 26)
        elif len(matched_urg) >= 2:
            shown = ", ".join(matched_urg[:5])
            add_finding("MEDIUM", "Suspicious Keywords", "Multiple urgency/action keywords",
                        f"Found phishing-style action words ({shown}) designed to prompt immediate clicks.", 16)
        elif matched_cred:
            shown = ", ".join(matched_cred[:4])
            add_finding("MEDIUM", "Suspicious Keywords", "Login/credential keyword on unverified domain",
                        f"Link asks for login/authentication ({shown}) on '{reg_domain}'. Double-check this site before entering any password.", 12)
        elif matched_fin:
            shown = ", ".join(matched_fin[:4])
            add_finding("LOW", "Suspicious Keywords", "Financial/payment terms detected",
                        f"Contains financial terms ({shown}). Confirm the exact domain before approving any transaction.", 8)
    else:
        if matched_cred:
            add_finding("PASS", "Suspicious Keywords", "Login page on verified domain",
                        f"Authentication path appears on the legitimate domain '{reg_domain}'.", 0)

    # ── Combo Amplification (real phishing rarely has just 1 signal) ──
    raw_score = sum(f.weight for f in findings)
    # Extra synergy penalty if HTTP + sensitive keywords
    if not is_https and total_kw > 0 and not is_trusted:
        raw_score += 12
    # Extra synergy penalty if impersonating a brand AND on a risky/free host
    if impersonated_brand and (tld in HIGH_RISK_TLDS or is_abused_host or is_ip):
        raw_score += 15
    # Extra synergy penalty if non-trusted domain with login keywords + risky TLD
    if not is_trusted and tld in HIGH_RISK_TLDS and (matched_cred or matched_urg):
        raw_score += 12

    risk_score = int(max(0, min(100, round(raw_score))))
    if is_trusted and not impersonated_brand and "@" not in raw_netloc and "xn--" not in hostname:
        # Trusted domain without spoofing/redirect tricks shouldn't be inflated by long path
        if not any(f.severity == "CRITICAL" for f in findings):
            risk_score = min(risk_score, 22)

    safety_score = 100 - risk_score

    # ── Verdict & Plain-English Advice ────────────────────────
    if risk_score >= 70:
        verdict = "Critical Phishing Risk"
        verdict_level = "critical"
        is_phishing = True
        confidence = min(0.99, 0.72 + (risk_score - 70) * 0.009)
        advice = [
            "Do NOT click, open, or reply to this link.",
            "Do NOT enter passwords, OTPs, bank details, or card numbers.",
            "If this claims to be from your bank or a known app, open their official app or type the official address manually.",
            "Report and delete the message immediately.",
        ]
    elif risk_score >= 45:
        verdict = "High Risk — Likely Phishing"
        verdict_level = "danger"
        is_phishing = True
        confidence = min(0.92, 0.62 + (risk_score - 45) * 0.011)
        advice = [
            "Avoid opening this link until you independently verify who sent it.",
            "Never enter login credentials or payment information on this page.",
            "Contact the sender through a trusted phone number or official website instead.",
        ]
    elif risk_score >= 22:
        verdict = "Suspicious — Proceed With Caution"
        verdict_level = "warn"
        is_phishing = False
        confidence = 0.55 + (45 - abs(risk_score - 33)) * 0.004
        advice = [
            "This link shows minor warning signs — verify the registered domain carefully before interacting.",
            "Be cautious about downloading files or entering personal information.",
            "If it's a shortened link, ask the sender for the full official URL.",
        ]
    else:
        verdict = "Safe / Low Risk"
        verdict_level = "safe"
        is_phishing = False
        confidence = min(0.97, 0.76 + (22 - risk_score) * 0.009)
        if not findings or all(f.severity == "PASS" for f in findings):
            add_finding("PASS", "Domain & Reputation", "No suspicious URL patterns detected",
                        "Length, domain structure, encoding, and keywords all look normal.", 0)
        advice = [
            "No major phishing signals were found in the link structure itself.",
            "Always stay alert: even a clean-looking URL can host a compromised page — verify the sender if unexpected.",
        ]

    # Sort findings by severity so users see critical alerts first
    sev_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "PASS": 4}
    findings.sort(key=lambda f: (sev_order.get(f.severity, 9), -f.weight))

    # Clamp category scores cleanly
    cat_risk = {k: max(0, min(100, v)) for k, v in cat_risk.items()}

    return URLAnalysisResult(
        original_input=original,
        normalized_url=normalized,
        defanged_url=defang_url(normalized),
        scheme=scheme,
        subdomain=subdomain,
        registered_domain=reg_domain,
        hostname=hostname,
        tld=tld,
        port=port,
        path=path,
        query=query,
        fragment=fragment,
        risk_score=risk_score,
        safety_score=safety_score,
        verdict=verdict,
        verdict_level=verdict_level,
        is_phishing=is_phishing,
        confidence=round(float(confidence), 4),
        is_trusted_domain=is_trusted,
        impersonated_brand=impersonated_brand,
        advice=advice,
        category_scores=cat_risk,
        findings=findings,
        lexical_features=lexical_features,
    )
