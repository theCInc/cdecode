# Security Policy

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately to **security@cinc.ci**. Do not open public GitHub issues for exploitable vulnerabilities.

Include:
- Affected version, module, and configuration
- Minimal reproduction input (regex, EBNF grammar, JSON Schema, invariant expression, or HTTP request)
- Expected vs. actual behavior

We aim to acknowledge reports within 2 business days.

## Security Design Properties

- **Zero Dynamic Code Execution**: `cdecode` contains zero calls to `eval()`, `exec()`, `__import__()`, `pickle.loads()`, or `subprocess(..., shell=True)`. All regular expressions, EBNF grammars, JSON Schemas, and semantic invariant DSL expressions are parsed via dedicated hand-written lexers and recursive-descent AST parsers.
- **Bounded Compilation Budgets**: Quantifier repetitions (`{m,n}`), integer `multipleOf` moduli, string `maxLength` DFA expansions, and pushdown call-stack depths enforce explicit numeric upper bounds to defend against algorithmic complexity (ReDoS / state-explosion) denial of service from untrusted schemas.
- **Constant-Time Bearer Token Verification**: The stdlib HTTP sidecar (`cdecode serve`) verifies `Authorization: Bearer <token>` headers via `hmac.compare_digest` and enforces a strict `1 MiB` request payload ceiling (`MAX_BODY_BYTES`).
- **Zero Telemetry & Zero Outbound Calls**: The core library makes no background network connections.

## Honest Scope & Operational Recommendations

- Deploy `cdecode serve` behind TLS termination inside a private VPC or localhost sidecar with `--token` authentication enabled; it is not designed to be exposed unauthenticated to the public internet.
- `cdecode` guarantees syntactic schema conformance, deterministic semantic invariant checking, and conformal selective abstention under exchangeability, **not** factual truthfulness against external world knowledge or authorization of downstream side effects. Pair structured decoding with runtime policy firewalls and source grounding (such as [`theCInc/cguard`](https://github.com/theCInc/cguard)).
