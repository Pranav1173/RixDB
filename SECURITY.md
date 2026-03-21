# Security Policy

## Supported Versions

Only the latest released version of RixDB receives security fixes.

| Version | Supported |
|---|---|
| Latest | ✓ |
| Older versions | ✗ |

---

## Scope

RixDB is an embedded, local-only library. It does not expose a network interface, does not accept remote connections, and does not transmit data. The attack surface is limited to:

- **Malformed index files** — a crafted `.hnsw` or `.meta` file that causes incorrect behavior when loaded
- **Malformed input vectors** — input that causes memory corruption or undefined behavior in the SIMD or HNSW layers
- **Path traversal** — the `path` argument at index creation or open could potentially be abused if not validated by the calling application
- **Integer overflow** — in dimension, capacity, or record count fields during index construction or load

The following are explicitly out of scope because RixDB has no network layer:

- Network-based attacks
- Authentication or authorization bypass
- Remote code execution via network
- Denial of service via network flooding

---

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Report vulnerabilities privately via GitHub's Security Advisories:

```
github.com/Pranav1173/rixdb → Security tab → Report a vulnerability
```

If you are unable to use GitHub's private reporting, email the maintainer directly. The email address is in the Git commit history.

### What to include in your report

- A clear description of the vulnerability
- The affected version(s)
- Steps to reproduce — a minimal reproducer is ideal
- The potential impact in your assessment
- Whether you have a proposed fix

---

## Response Process

```
Day 0:    Vulnerability reported privately
Day 1–2:  Acknowledgement sent to reporter
Day 7:    Initial assessment and severity classification
Day 30:   Fix developed, tested, and reviewed
Day 31:   Patched release published
Day 32:   Public disclosure via GitHub Security Advisory
```

For critical vulnerabilities the timeline will be accelerated. For low-severity issues it may be extended if the fix requires significant changes.

---

## Severity Classification

| Severity | Criteria | Example |
|---|---|---|
| Critical | Memory corruption, arbitrary code execution | Stack overflow via crafted index file |
| High | Data corruption, process crash via crafted input | Integer overflow in record count field |
| Medium | Incorrect behavior with security implications | Path traversal in index path argument |
| Low | Minor issues with limited practical impact | Information leak via error messages |

---

## Acknowledgements

Security researchers who responsibly disclose vulnerabilities will be credited in the release notes and in a `SECURITY_ACKNOWLEDGEMENTS.md` file unless they prefer to remain anonymous.

---

## Known Limitations

RixDB trusts index files loaded from disk. If an attacker can write to the directory containing your index files, they can potentially cause RixDB to load malformed data. Protect the index directory with appropriate filesystem permissions. Do not load index files from untrusted sources.