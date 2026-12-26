# Security policy

## Reporting a problem

Please **don't open a public issue** for a security problem. Report it privately on GitHub:
https://github.com/sahilsnghai/candor-ml/security/advisories/new (only the maintainer sees it).

Say what you found, how to reproduce it, and what someone could do with it. You should get an answer within
7 days. Once it is fixed, the fix is released and the report is published, with credit to you if you want it.

## Supported versions

Only the latest release gets security fixes.

## How Candor is meant to run

Candor is built for **one person on their own computer**. Knowing this helps you judge what counts as a problem:

- By default the server only answers **this computer** (`127.0.0.1`). Without login it refuses to start on a
  network address unless you pass `--insecure`, and then every page shows a red "Not protected" banner.
- With login on (`python scripts/users.py add NAME --role admin`), every request needs a token. Tokens are stored
  hashed. Use HTTPS if anyone else can reach the server.
- Uploaded files and settings paths are limited to the dataset folders and `data_dirs`
  (`configuration.json`); paths are resolved before they are checked.
- Changes (POST, DELETE…) sent from other web sites are refused.
- Your data never leaves the computer. Only the pretrained forecasting models are downloaded, once, from
  huggingface.co (see `docs/HELP.md` section 1).

Things we treat as security problems: reading or changing another user's data or models, reaching files outside
the allowed folders, getting around login or roles, making the server run code it shouldn't, and data leaving the
computer without you asking for it.

Not a security problem on its own: anything you can only do as an admin, or on a server you started with
`--insecure` on a network you don't trust.

**Saved models are pickle files.** Loading a `model.pkl` runs code from it, so only load models you trained
yourself or got from someone you trust. Candor only loads models from its own storage folder.
