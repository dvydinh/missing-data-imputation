from google.colab import userdata


def secret(names, required=True):
    for name in names:
        try:
            value = userdata.get(name)
            if value:
                return value.strip()
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
            continue
    if required:
        raise RuntimeError("Add and enable a Colab secret named " + names[0] + ".")
    return None


def checkout():
    import os
    import re
    import subprocess
    import tempfile
    from pathlib import Path
    from urllib.parse import urlsplit

    repository_url = secret(["MDI_REPO_URL", "GITHUB_REPO_URL", "REPO_URL"])
    access_token = secret(["MDI_GITHUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"], required=False)
    git_ref = secret(["MDI_GIT_REF"], required=False) or "main"
    parsed = urlsplit(repository_url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != "github.com"
        or parsed.query
        or parsed.fragment
        or not re.fullmatch(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?", parsed.path)
    ):
        raise ValueError("Use a credential-free HTTPS GitHub repository URL.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/_.-]{0,200}", git_ref):
        raise ValueError("Invalid repository reference.")
    REPO = Path("/content/missing-data-imputation-generator")
    environment = os.environ.copy()
    environment["GIT_TERMINAL_PROMPT"] = "0"
    with tempfile.TemporaryDirectory(prefix="imputation-git-") as temporary:
        helper = Path(temporary) / "askpass.py"
        helper.write_text(
            "#!/usr/bin/env python3\nimport os,sys\n"
            "print('x-access-token' if 'username' in sys.argv[1].lower() else os.environ.get('MDI_READ_TOKEN',''))\n"
        )
        helper.chmod(0o700)
        environment["GIT_ASKPASS"] = str(helper)
        environment["MDI_READ_TOKEN"] = access_token or ""

        def git(arguments):
            result = subprocess.run(["git", *arguments], env=environment, capture_output=True, text=True)
            if result.returncode:
                message = result.stderr.replace(access_token, "[redacted]") if access_token else result.stderr
                raise RuntimeError(message.strip())
            return result.stdout.strip()

        if not REPO.exists():
            git(["clone", "--no-checkout", "--depth", "1", repository_url, str(REPO)])
        elif git(["-C", str(REPO), "status", "--porcelain"]):
            raise RuntimeError("The Colab checkout has local changes; preserve them before rerunning setup.")
        if git(["-C", str(REPO), "remote", "get-url", "origin"]) != repository_url:
            raise RuntimeError("The existing checkout belongs to a different repository.")
        git(["-C", str(REPO), "fetch", "--depth", "1", "origin", git_ref])
        git(["-C", str(REPO), "checkout", "--detach", "FETCH_HEAD"])
    return REPO
