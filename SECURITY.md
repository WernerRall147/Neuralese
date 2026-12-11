# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately using GitHub's
[**Report a vulnerability**](https://github.com/WernerRall147/Neuralese/security/advisories/new)
form, on the repository's **Security** tab. Do not open a public issue.

Include the affected component, steps to reproduce and the impact you expect. We aim to
acknowledge reports within a week.

## Scope

In scope is the toolkit in `neuralese/`, in particular:

- authentication, Host and Origin checks in the `neuralese-lab serve` HTTP API;
- leaking upstream API keys or `HF_TOKEN`, for example through errors, logs or redirects;
- integrity checks in model downloads (`weights.py`) and safetensors parsing;
- packet and response parsing that crashes, hangs or exhausts memory on untrusted input.

Out of scope:

- disagreements about findings (open an issue);
- model behaviour such as jailbreaks or harmful generations;
- problems that need you to expose the lab server to an untrusted network, which the
  documentation tells users not to do.

## Design notes

- The lab server binds to loopback by default and requires a bearer token.
- It checks Host and Origin headers, and limits request bodies to 1 MiB of strict JSON.
- It logs no requests and stores nothing.
- API keys are read only from environment variables. They are sent only over HTTPS or to
  loopback, and redirects are refused.
- Model downloads are pinned to a commit and verified by SHA-256.
- **Do not expose the server through port forwarding, tunnels or proxies.**
