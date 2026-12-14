# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Prepares the offline bundle of Albireo, which installs or updates a computer without network
from a disk or a memory card.

    python3 make_offline_bundle.py <output folder> [--models <id,id,...> | --all]
                                   [--installer <albireo-setup-online.exe>]
                                   [--complete <albireo-setup.exe>] [--from <folder>]...
                                   [--dist <folder>] [--sign <albireo-sign> | --no-verify]

The bundle holds the signed catalog and the signed update feed that the website serves in the
folder of the versions (ALBIREO_DISTRIBUTION_URL of common/version.h), or those of the folder
--dist names, the folder of the publication of the chain of the website for instance
(~/work/cydral-website/releases/files/albireo/dist); the installer the feed announces; and in
its models folder the models chosen, each model that reads images with its projector: by
default the default language model and the default embedding model of the catalog, which the
search in the documents needs.  The installer is taken from --installer when given, else from
the folder of --dist when it holds it, else downloaded from the folder of the versions on the
website, under the name the feed gives it there.  --complete adds the complete installer of the
version, which carries the models that come with Albireo: the default models are then left out,
unless --models or --all name models; each model is taken from the folders of --from when one
of their files has its size and its SHA-256, else downloaded from the addresses of the catalog.
The installer of the updates and the files of the models are checked against the hashes of the
signed files before they enter the bundle, the complete installer must carry the version of the
feed, and the signed files enter the bundle once its installer is there.  The signatures are
checked with albireo-sign (--sign, else build-albireo/bin of the repository, else the PATH); the
program stops when it is not found, unless --no-verify leaves that check to the service.  A
download stops when the server sends more than the feed or the catalog announces.

The bundle is used in one of three ways:
- its installer, albireo-setup-complete-<version>.exe when --complete added it, else
  albireo-setup-online-<version>.exe, started from the bundle installs Albireo, and the service
  installs the catalog and the models at its first start;
- the Import button of the Models window, given the folder of the bundle, installs the
  catalog, the models and the update of an installed copy;
- the content of the bundle copied into the import folder of the data folder
  (C:\\ProgramData\\Albireo\\import) is installed by the service within a minute.
"""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_feed  # noqa: E402
import publish_release  # noqa: E402

README = """Albireo {version}, offline bundle of {date}

Content
- catalog.json, catalog.json.sig: the signed catalog of the models;
- feed.json, feed.json.sig, {installer}: the signed update and its installer;
- models: {models}.{complete_en}

New installation: start {first} from this folder. The service installs the catalog
and the models at its first start.

Installed computer: in the Models window, Import, then choose this folder; or copy the
content of this folder into C:\\ProgramData\\Albireo\\import, which the service reads within
a minute. The update is installed at the next start of the service.

----

Albireo {version}, paquet hors ligne du {date}

Contenu
- catalog.json, catalog.json.sig : le catalogue signé des modèles ;
- feed.json, feed.json.sig, {installer} : la mise à jour signée et son installateur ;
- models : {models}.{complete_fr}

Nouvelle installation : lancer {first} depuis ce dossier. Le service installe le
catalogue et les modèles à son premier démarrage.

Ordinateur déjà équipé : dans la fenêtre Modèles, Importer, puis choisir ce dossier ; ou
copier le contenu de ce dossier dans C:\\ProgramData\\Albireo\\import, que le service lit dans
la minute. La mise à jour s'installe au prochain démarrage du service.
"""


def download(url, out, expected_size, gzip_part=False, label="", whole=None, compressed_size=None):
    """Writes the content of url to the open file out, inflated when gzip_part, and returns
    the SHA-256 and the size of what was written; whole also receives the content.  The
    transfer stops with an error when the server sends more bytes than announced, the
    compressed_size of a compressed part or else expected_size, when a compressed part
    inflates beyond expected_size, and when the connection ends before the size the server
    announced."""
    h = hashlib.sha256()
    written = 0
    received = 0
    shown = 0.0
    announced = compressed_size if gzip_part else expected_size
    inflate = zlib.decompressobj(16 + zlib.MAX_WBITS) if gzip_part else None
    req = urllib.request.Request(url, headers={"User-Agent": "albireo-bundle"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            length = r.headers.get("Content-Length", "").strip()
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                received += len(block)
                if received > announced:
                    raise RuntimeError("%s sends more than the %d bytes announced" % (url, announced))
                if inflate:
                    # One byte beyond the rest of the part tells a part that inflates too far.
                    block = inflate.decompress(block, expected_size - written + 1)
                    if written + len(block) > expected_size:
                        raise RuntimeError("%s inflates beyond the %d bytes announced" % (url, expected_size))
                out.write(block)
                h.update(block)
                if whole is not None:
                    whole.update(block)
                written += len(block)
                if time.monotonic() - shown >= 2:
                    shown = time.monotonic()
                    print("\r  %s: %d of %d MB" % (label, written >> 20, expected_size >> 20), end="",
                          file=sys.stderr)
            # The reading of a content of announced length stops without an error when the
            # connection closes before its end.
            if length.isdigit() and received < int(length):
                raise RuntimeError("the transfer of %s was cut off after %d bytes" % (url, received))
            if inflate:
                tail = inflate.flush()
                if written + len(tail) > expected_size:
                    raise RuntimeError("%s inflates beyond the %d bytes announced" % (url, expected_size))
                out.write(tail)
                h.update(tail)
                if whole is not None:
                    whole.update(tail)
                written += len(tail)
    except urllib.error.HTTPError as e:
        raise RuntimeError("%s cannot be downloaded: the request is answered with the status %d" % (url, e.code))
    except http.client.IncompleteRead:
        raise RuntimeError("the transfer of %s was cut off after %d bytes" % (url, received))
    except zlib.error as e:
        raise RuntimeError("%s is not a valid gzip part (%s)" % (url, e))
    print("\r  %s: %d of %d MB" % (label, written >> 20, expected_size >> 20), file=sys.stderr)
    return h.hexdigest(), written


def remove_partial(path):
    """Removes the partial file of a transfer, which a completed transfer has renamed."""
    try:
        os.remove(path)
    except OSError:
        pass


def local_files(folders):
    by_size = {}
    for folder in folders:
        for dirpath, _, names in os.walk(folder):
            for n in names:
                if n.endswith(".gguf"):
                    path = os.path.join(dirpath, n)
                    by_size.setdefault(os.path.getsize(path), []).append(path)
    return by_size


def bundle_file(label, parts, size, sha256, name, models_dir, by_size, placed):
    """Places in models_dir, under name, the file of the catalog that parts make up, of that size
    and SHA-256: kept when it is there already, else copied from a file of the folders of --from,
    else downloaded part by part.  placed maps the names given so far to their SHA-256: two
    files of one name stop the program."""
    if placed.setdefault(name, sha256) != sha256:
        raise RuntimeError("%s: another file of the bundle is named %s already" % (label, name))
    target = os.path.join(models_dir, name)
    if os.path.isfile(target) and os.path.getsize(target) == size and make_feed.sha256_of(target) == sha256:
        print("%s: already in the bundle" % label)
        return target
    partial = target + ".partial"
    try:
        for path in by_size.get(size, []):
            if make_feed.sha256_of(path) == sha256:
                shutil.copyfile(path, partial)
                os.replace(partial, target)
                print("%s: copied from %s" % (label, path))
                return target
        whole = hashlib.sha256()
        with open(partial, "wb") as out:
            for i, part in enumerate(parts):
                gzip_part = part.get("compression") == "gzip"
                if gzip_part and not part.get("compressed_size"):
                    raise RuntimeError("%s: the catalog gives no compressed size for the part %s"
                                       % (label, part["url"]))
                progress = "%s %d/%d" % (label, i + 1, len(parts))
                sha, written = download(part["url"], out, part["size"], gzip_part, progress, whole,
                                        part.get("compressed_size"))
                if sha != part["sha256"] or written != part["size"]:
                    raise RuntimeError("%s: the part %s does not match the catalog" % (label, part["url"]))
        if whole.hexdigest() != sha256:
            raise RuntimeError("%s: the file does not match the catalog" % label)
        os.replace(partial, target)
    finally:
        remove_partial(partial)
    print("%s: downloaded" % label)
    return target


def bundle_model(entry, models_dir, by_size, placed):
    """Places the model of a catalog entry in models_dir, with the projector of a model that reads
    images, under the names the service looks for (host/models.cpp, bundle_file()): the name of
    the published file when it comes in one part, else <id>.gguf and <id>.mmproj.gguf.  Returns
    the size of the files of the model."""
    files = entry["files"]
    name = os.path.basename(files[0]["url"]) if len(files) == 1 else entry["id"] + ".gguf"
    bundle_file(entry["id"], files, entry["size"], entry["sha256"], name, models_dir, by_size, placed)
    total = entry["size"]
    projector = entry.get("projector")
    if projector:
        parts = projector["files"]
        name = os.path.basename(parts[0]["url"]) if len(parts) == 1 else entry["id"] + ".mmproj.gguf"
        bundle_file("the projector of %s" % entry["id"], parts, projector["size"], projector["sha256"], name,
                    models_dir, by_size, placed)
        total += projector["size"]
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--models", help="identifiers of the catalog, separated by commas")
    which.add_argument("--all", action="store_true")
    p.add_argument("--installer")
    p.add_argument("--complete")
    p.add_argument("--from", dest="sources", action="append", default=[])
    p.add_argument("--dist", help="folder of the signed feed and of the signed catalog, in place of those the "
                   "website serves")
    check = p.add_mutually_exclusive_group()
    check.add_argument("--sign")
    check.add_argument("--no-verify", action="store_true",
                       help="copy the signed files without checking their signatures, left to the service")
    a = p.parse_args()

    # The folder the signed files of the website are downloaded to, when no folder is given for them.
    downloaded = None
    try:
        signer = None
        if a.no_verify:
            print("--no-verify: the signatures are checked by the service only")
        else:
            try:
                signer = publish_release.find_signer(a.sign)
            except RuntimeError as e:
                raise RuntimeError("%s; --no-verify leaves the check of the signatures to the service" % e)
        dist = a.dist
        # Where the signed files come from, for the messages.
        origin = dist or publish_release.published_address()
        if dist:
            for name in publish_release.SIGNED:
                if not os.path.isfile(os.path.join(dist, name)):
                    raise RuntimeError("%s holds no %s: --dist names a folder that holds the signed feed and the "
                                       "signed catalog, and without it the files the website serves are taken"
                                       % (dist, name))
        else:
            dist = downloaded = tempfile.mkdtemp(prefix="albireo-bundle-")
            for name in publish_release.SIGNED:
                try:
                    data = publish_release.fetch(origin + "/" + name, 16 << 20, "albireo-bundle")
                except urllib.error.HTTPError as e:
                    raise RuntimeError("%s/%s cannot be downloaded: the request is answered with the status %d; "
                                       "--dist names a folder that holds the signed feed and the signed catalog"
                                       % (origin, name, e.code))
                except (OSError, http.client.HTTPException) as e:
                    raise RuntimeError("%s/%s cannot be downloaded: %s" % (origin, name, e))
                with open(os.path.join(dist, name), "wb") as f:
                    f.write(data)
        for name in ("catalog.json", "feed.json"):
            if signer and subprocess.run(publish_release.verify_command(signer, os.path.join(dist, name)),
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                raise RuntimeError("the signature of %s of %s does not verify" % (name, origin))

        with open(os.path.join(dist, "catalog.json"), encoding="utf-8") as f:
            catalog = json.load(f)
        with open(os.path.join(dist, "feed.json"), encoding="utf-8") as f:
            stable = json.load(f)["channels"]["stable"]

        installer = stable["installer"]
        # The name of the installer beside the feed, in the folder of the versions.
        installer_name = installer.get("file")
        if not installer.get("size") or not installer_name:
            raise RuntimeError("the feed of %s announces no installer" % origin)
        if a.complete:
            make_feed.check_installer(a.complete, stable["version"])
        os.makedirs(os.path.join(a.output, "models"), exist_ok=True)
        target = os.path.join(a.output, installer_name)
        # The installer the folder of the signed files holds beside its feed.
        beside_feed = os.path.join(dist, installer_name)
        if a.installer:
            if os.path.getsize(a.installer) != installer["size"] \
                    or make_feed.sha256_of(a.installer) != installer["sha256"]:
                raise RuntimeError("%s is not the installer the feed announces" % a.installer)
            shutil.copyfile(a.installer, target)
        elif os.path.isfile(target) and make_feed.sha256_of(target) == installer["sha256"]:
            pass
        elif os.path.isfile(beside_feed) and os.path.getsize(beside_feed) == installer["size"] \
                and make_feed.sha256_of(beside_feed) == installer["sha256"]:
            shutil.copyfile(beside_feed, target)
        else:
            partial = target + ".partial"
            try:
                # The folder of the versions on the website, where the services read it.
                address = publish_release.published_address() + "/" + installer_name
                try:
                    with open(partial, "wb") as out:
                        sha, size = download(address, out, installer["size"], label=installer_name)
                except RuntimeError as e:
                    raise RuntimeError("%s; --installer names the installer of version %s when the website does "
                                       "not serve it" % (e, stable["version"]))
                if sha != installer["sha256"] or size != installer["size"]:
                    raise RuntimeError("the installer downloaded does not match the feed")
                os.replace(partial, target)
            finally:
                remove_partial(partial)
        print("%s: version %s" % (installer_name, stable["version"]))
        complete_name = None
        if a.complete:
            complete_name = "albireo-setup-complete-%s.exe" % stable["version"]
            shutil.copyfile(a.complete, os.path.join(a.output, complete_name))
            print("%s: the complete installer, with the models that come with Albireo" % complete_name)
            # The models of a complete installer that would reach the 4 GiB Windows runs lie beside it.
            models = os.path.splitext(a.complete)[0] + ".models"
            beside = os.path.splitext(complete_name)[0] + ".models"
            if os.path.isfile(models):
                shutil.copyfile(models, os.path.join(a.output, beside))
                print("%s: the models of the complete installer, beside it" % beside)
            elif os.path.isfile(os.path.join(a.output, beside)):
                os.remove(os.path.join(a.output, beside))
        # The signed files enter the bundle once its installer is there.
        for name in publish_release.SIGNED:
            shutil.copyfile(os.path.join(dist, name), os.path.join(a.output, name))

        entries = catalog["models"]
        if a.all:
            chosen = entries
        elif a.models:
            wanted = [m.strip() for m in a.models.split(",") if m.strip()]
            unknown = [m for m in wanted if m not in {e["id"] for e in entries}]
            if unknown:
                raise RuntimeError("not in the catalog: " + ", ".join(unknown))
            chosen = [e for e in entries if e["id"] in wanted]
        elif complete_name:
            chosen = []
        else:
            chosen = [e for e in entries if e.get("default")]
        by_size = local_files(a.sources)
        total = 0
        placed = {}
        for e in chosen:
            total += bundle_model(e, os.path.join(a.output, "models"), by_size, placed)

        with open(os.path.join(a.output, "README.txt"), "w", encoding="utf-8", newline="\r\n") as f:
            complete_en = ("\n- %s: the complete installer, with the models that come with Albireo."
                           % complete_name) if complete_name else ""
            complete_fr = ("\n- %s : l'installateur complet, avec les modèles livrés avec Albireo."
                           % complete_name) if complete_name else ""
            beside = os.path.splitext(complete_name)[0] + ".models" if complete_name else ""
            if beside and os.path.isfile(os.path.join(a.output, beside)):
                complete_en += "\n- %s: its models, which stay beside it." % beside
                complete_fr += "\n- %s : ses modèles, qui restent à côté de lui." % beside
            f.write(README.format(version=stable["version"], date=catalog["updated"][:10], installer=installer_name,
                                  models=", ".join(e["id"] for e in chosen) or "-",
                                  first=complete_name or installer_name, complete_en=complete_en,
                                  complete_fr=complete_fr))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError,
            http.client.HTTPException) as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    finally:
        if downloaded:
            shutil.rmtree(downloaded, ignore_errors=True)
    print("bundle %s: installer %s, %d models, %.2f GB of models"
          % (a.output, stable["version"], len(chosen), total / 1e9))
    return 0


if __name__ == "__main__":
    sys.exit(main())
