# Security policy

## Report a problem

Please don't open a public issue. On this repository's **Security** tab, choose
**Report a vulnerability**. Only the maintainer sees the report.

Include what you did, what happened and what you expected. Please don't test
against anyone else's deployment or use real card data.

This is a project by one person, so there is no promised response time.

## What is supported

Only the newest commit on `main`. There are no maintained release branches.

## What to know before you deploy it

- A token's holder can score transactions for any `user_id`. Give tokens to
  your own backend, not to end users.
- Files in `MODEL_PATH` run code when they load. Keep that folder writable only
  by people you trust.
- Serve it over HTTPS. The service itself speaks plain HTTP.
- Change `POSTGRES_PASSWORD` before you share the Docker setup.
- The project has had no independent security review.
