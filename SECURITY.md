# Security policy

## Reporting a problem

Please **don't open a public issue** for a security problem. Report it privately through [GitHub's advisory form](https://github.com/AnasSAV/ECHO/security/advisories/new), with

- the steps to reproduce it
- what an attacker could do with it
- a possible fix, if you have one

If you can't open the form, ask [the maintainer](https://github.com/AnasSAV) for a private way to send the details, without describing the problem in public. We aim to answer within 48 hours and to have a fix within 14 days, depending on how complex it is. If you like, we name you when the fix is published.

## Supported versions

The latest release gets security fixes, and they reach the `main` branch first. Release 1.0.0 has known problems that 2.0.0 fixes, so don't run it anywhere other people can reach.

## What's in scope

- Reaching another session's uploads, datasets, results, models or tokens
- Reading or writing files outside the folders ECHO uses
- Running code on the server, for example through an audio file, a CSV file or a model from Hugging Face
- Running script in another person's browser

Please test on [a copy of your own](docs/INSTALLATION.md), not on someone else's server.

## How it's protected

- **Sessions** are random ids in an `HttpOnly` cookie. A recording can only be downloaded by the session that uploaded it, and is stored under a random name (in release 2.0.0, anyone who knows that name can download it). Custom datasets and their results belong to one session as well.
- **File names and paths** from outside are cleaned, and anything that points outside the folder for uploads is refused.
- **Uploads** are limited to a few audio formats and in size, and are deleted after the session expires.
- **Users' own models** are only loaded from `safetensors` files, and no code from a repository is downloaded or run. Models and access tokens are held in memory and never written to disk.
- **A public server** can [limit what each visitor uses up](docs/DEPLOYMENT.md#limits-for-a-public-server), and [runs in a sandbox](docs/DEPLOYMENT.md#without-docker-behind-a-cloudflare-tunnel) when it is installed with `deploy/install.sh`.
- **Voices** worked out from a user's recordings stay in memory and are forgotten an hour after their last use.

## Known limitations

- **There are no user accounts.** Anyone who can open the page can use it. Put a login in front of it if it shouldn't be public.
- **Limits per visitor are off by default.** Set [them](docs/DEPLOYMENT.md#limits-for-a-public-server) if strangers can reach the server. They go by the address on the internet, so someone with many addresses gets around them.
- The session cookie is only limited to HTTPS when `COOKIE_SECURE=true` is set; see [Deployment](docs/DEPLOYMENT.md#https).
- Models set with `EXTRA_MODELS` are trusted, so only add ones from sources you trust.

If you analyse recordings of people, make sure that they agree to it and that you follow the data protection rules that apply to you.
