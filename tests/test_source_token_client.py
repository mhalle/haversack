"""The client sends a source's own token when asked, and nowhere else (2027-01-01).

The server had read ``Haversack-Source-Token`` since the archive sources, and no client sent
it: a private Hugging Face dataset took a hand-written request. ``RemoteClient(source_tokens=)``
and ``--with-hf-token`` send it, on the submit that names that source, and a redirect never
carries it on.
"""
from __future__ import annotations

import pytest

httpx = pytest.importorskip("httpx")

from haversack.client import RemoteClient, RemoteError, hugging_face_token   # noqa: E402
from haversack.errors import InputError                                      # noqa: E402

HF = "hf:org/repo@" + "a" * 40 + "/scan.nii.gz"
HEADER = "haversack-source-token"


@pytest.fixture(autouse=True)
def no_token_here(monkeypatch, tmp_path):
    """No test reads the developer's own login."""
    for k in ("HF_TOKEN", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))


def _client(handler=None, **kw):
    seen = []

    def record(request):
        seen.append(request)
        return handler(request) if handler else httpx.Response(202, json={"id": "j"})
    rc = RemoteClient("http://testserver", token="server-secret", **kw)
    rc._http = httpx.Client(base_url="http://testserver", headers=dict(rc._http.headers),
                            transport=httpx.MockTransport(record), follow_redirects=True)
    return rc, seen


def test_the_submit_naming_the_source_carries_its_token():
    rc, seen = _client(source_tokens={"hf": "hf_x"})
    assert rc.submit(HF, "t") == "j"
    assert seen[0].headers[HEADER] == "hf=hf_x"
    assert seen[0].headers["authorization"] == "Bearer server-secret"


def test_no_other_request_carries_it(tmp_path):
    rc, seen = _client(source_tokens={"hf": "hf_x"})
    rc.submit("idc:0051bec9", "t")
    scan = tmp_path / "scan.nii.gz"
    scan.write_bytes(b"x")
    rc.submit(scan, "t")
    rc.status("j")
    assert len(seen) == 3 and not any(HEADER in r.headers for r in seen)


def test_a_client_given_no_token_sends_none(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_ambient")
    rc, seen = _client()
    rc.submit(HF, "t")
    assert HEADER not in seen[0].headers


def test_a_redirect_that_would_repeat_the_request_is_refused():
    rc, seen = _client(lambda r: httpx.Response(307, headers={"Location": "https://other/v1/jobs"}),
                       source_tokens={"hf": "hf_x"})
    with pytest.raises(RemoteError, match="https://other/v1/jobs") as e:
        rc.submit(HF, "t")
    assert len(seen) == 1 and "hf_x" not in str(e.value)


@pytest.mark.parametrize("where", ["http://testserver/later", "https://other/later"])
def test_see_other_is_followed_without_the_source_token(where):
    def handler(r):
        return (httpx.Response(303, headers={"Location": where}) if r.method == "POST"
                else httpx.Response(200, json={"id": "j"}))
    rc, seen = _client(handler, source_tokens={"hf": "hf_x"})
    assert rc.submit(HF, "t") == "j"
    assert [r.method for r in seen] == ["POST", "GET"] and HEADER not in seen[1].headers
    assert ("authorization" in seen[1].headers) == (seen[1].url.host == "testserver")


@pytest.mark.parametrize("bad", ["", "a,zenodo=b", "a b", "a\nb"])
def test_a_token_the_header_cannot_hold_is_refused_unquoted(bad):
    with pytest.raises(InputError) as e:
        RemoteClient("http://testserver", source_tokens={"hf": bad})
    assert not bad or bad not in str(e.value)


def test_where_the_hugging_face_token_is_looked_for(monkeypatch, tmp_path):
    with pytest.raises(InputError, match="HF_TOKEN"):
        hugging_face_token()
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "token").write_text("hf_file\n")
    assert hugging_face_token() == "hf_file"
    (tmp_path / "named").write_text("hf_named")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "named"))
    assert hugging_face_token() == "hf_named"
    monkeypatch.setenv("HF_TOKEN", " hf_env\n")
    assert hugging_face_token() == "hf_env"


@pytest.mark.parametrize("command", [["submit", "--task", "t"], ["embed", "--encoder", "e"]])
def test_the_flag_sends_it_and_only_the_flag(command, monkeypatch, capsys):
    from haversack import cli, client
    made = []

    class Double:
        def __init__(self, server, **kw):
            made.append(kw.get("source_tokens"))

        def submit(self, *a, **kw):
            return "j"
    monkeypatch.setattr(client, "RemoteClient", Double)
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    base = ["remote", "--server", "http://s", "--token", "t", command[0], HF, *command[1:], "--no-wait"]
    assert not cli.main(base)
    assert not cli.main([*base, "--with-hf-token"])
    assert made == [None, {"hf": "hf_x"}]
    other = [a if a != HF else "idc:0051bec9" for a in base]
    try:
        code = cli.main([*other, "--with-hf-token"])
    except SystemExit as e:
        code = e.code
    assert code and len(made) == 2 and "hf: input" in capsys.readouterr().err
