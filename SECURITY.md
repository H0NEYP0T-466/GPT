# Security Policy

## 🛡 Reporting a Vulnerability

We take security vulnerabilities seriously. If you discover a security issue in this project, please report it responsibly.

### How to Report

**Please do NOT open a public issue for security vulnerabilities.**

Instead, report via one of the following methods:

1. **GitHub Issues (private):** [Open a security advisory](https://github.com/H0NEYP0T-466/GPT/security/advisories/new)
2. **Email:** [fa-23-bscs-466@lgu.edu.pk](mailto:fa-23-bscs-466@lgu.edu.pk) (include `[SECURITY]` in the subject line)

### What to Include

- A clear description of the vulnerability
- Steps to reproduce the issue
- Potential impact assessment
- Suggested fix (if any)
- Your contact information for follow-up

### Response Timeline

| Stage | Timeframe |
|-------|-----------|
| Initial acknowledgment | Within 48 hours |
| Investigation & assessment | Within 7 days |
| Fix or mitigation | Within 30 days (depending on severity) |
| Public disclosure | Coordinated with reporter |

---

## 🔒 Supported Versions

| Version | Supported |
|---------|-----------|
| main (latest) | ✅ Yes |
| < main | ❌ No |

Only the latest `main` branch receives security updates.

---

## 🛠 Security Best Practices

When contributing to or deploying this project:

- **Never hardcode secrets** (API keys, tokens, passwords). Use environment variables or a secret manager.
- **Validate all user input** at system boundaries.
- **Use parameterized queries** for any database operations.
- **Sanitize HTML output** to prevent XSS.
- **Enable CSRF protection** for state-changing endpoints.
- **Use rate limiting** on public APIs.
- **Keep dependencies updated** — run `pip audit` and `npm audit` regularly.

---

## 🔍 Known Security Considerations

- The `/generate` endpoint has CORS set to `allow_origins=["*"]` — restrict this in production.
- No authentication is implemented on the API — add auth before exposing publicly.
- Model weights are loaded from a local file path — validate paths to prevent directory traversal.

---

## 📬 Contact

For security-related questions or concerns, contact:

- **Email:** [fa-23-bscs-466@lgu.edu.pk](mailto:fa-23-bscs-466@lgu.edu.pk)
- **GitHub:** [@H0NEYP0T-466](https://github.com/H0NEYP0T-466)

---

Thank you for helping keep this project safe! 🙏
