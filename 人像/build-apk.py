#!/usr/bin/env python3
"""Build and verify the offline Android APK using JDK 17 and Android SDK 35."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "app/src/main"
SDK = Path(os.environ.get("ANDROID_SDK_ROOT") or os.environ.get("ANDROID_HOME")
           or Path.home() / "Library/Android/sdk")
TOOLS = SDK / "build-tools/35.0.0"
PLATFORM = SDK / "platforms/android-35/android.jar"
JAVA = Path(os.environ["JAVA_HOME"]) / "bin" if os.environ.get("JAVA_HOME") else None
OUT = ROOT / "dist/shiguang-frames.apk"
KEYSTORE = Path(os.environ.get("ANDROID_DEBUG_KEYSTORE")
                or Path.home() / ".android/debug.keystore")


def run(*args, env=None):
    subprocess.run([str(arg) for arg in args], env=env, check=True)


def java_tool(name):
    return JAVA / name if JAVA else name


def unpack_dependencies(work):
    jars = sorted((ROOT / "app/libs").glob("*.jar"))
    natives = {}
    for archive in sorted((ROOT / "app/libs").glob("*.aar")):
        with ZipFile(archive) as aar:
            for name in aar.namelist():
                if name == "classes.jar" or (name.startswith("libs/") and name.endswith(".jar")):
                    path = work / (archive.stem + "-" + Path(name).name)
                    path.write_bytes(aar.read(name))
                    jars.append(path)
                elif name.startswith("jni/arm64-v8a/") and name.endswith(".so"):
                    entry = "lib/" + name[len("jni/"):]
                    if entry in natives:
                        raise ValueError(f"Duplicate native library: {entry}")
                    natives[entry] = aar.read(name)
    return jars, natives


def build(work):
    generated = work / "generated"
    classes = work / "classes"
    dex = work / "dex"
    for folder in (generated, classes, dex):
        folder.mkdir()
    unsigned = work / "unsigned.apk"
    link = [TOOLS / "aapt2", "link", "-o", unsigned, "-I", PLATFORM,
            "--manifest", MAIN / "AndroidManifest.xml", "--java", generated]
    if (MAIN / "res").is_dir():
        resources = work / "resources.zip"
        run(TOOLS / "aapt2", "compile", "--dir", MAIN / "res", "-o", resources)
        link.append(resources)
    if (MAIN / "assets").is_dir():
        link.extend(["-A", MAIN / "assets"])
    run(*link)

    jars, native_libs = unpack_dependencies(work)
    sources = sorted((MAIN / "java").rglob("*.java")) + sorted(generated.rglob("*.java"))
    classpath = os.pathsep.join(str(p) for p in [PLATFORM, *jars])
    bootclasspath = os.pathsep.join(str(p) for p in [TOOLS / "core-lambda-stubs.jar", PLATFORM])
    run(java_tool("javac"), "-encoding", "UTF-8", "-source", "8", "-target", "8",
        "-bootclasspath", bootclasspath, "-classpath", classpath, "-d", classes, *sources)
    compiled = work / "app.jar"
    run(java_tool("jar"), "cf", compiled, "-C", classes, ".")
    run(TOOLS / "d8", "--release", "--min-api", "29", "--lib", PLATFORM,
        "--output", dex, compiled, *jars)
    with ZipFile(unsigned, "a") as apk:
        for path in sorted(dex.glob("*.dex")):
            apk.write(path, path.name, ZIP_STORED)
        for name, blob in native_libs.items():
            apk.writestr(name, blob, ZIP_STORED)

    aligned = work / "aligned.apk"
    run(TOOLS / "zipalign", "-f", "-P", "16", "4", unsigned, aligned)
    if not KEYSTORE.exists():
        KEYSTORE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        run(java_tool("keytool"), "-genkeypair", "-noprompt", "-keystore", KEYSTORE,
            "-storepass", "android", "-keypass", "android", "-alias", "androiddebugkey",
            "-keyalg", "RSA", "-keysize", "3072", "-validity", "10000",
            "-dname", "CN=Android Debug,O=Android,C=US")
        KEYSTORE.chmod(0o600)
    signed = work / "signed.apk"
    run(TOOLS / "apksigner", "sign", "--ks", KEYSTORE, "--ks-key-alias", "androiddebugkey",
        "--ks-pass", "pass:android", "--key-pass", "pass:android",
        "--v4-signing-enabled", "false", "--out", signed, aligned)
    run(TOOLS / "apksigner", "verify", "--verbose", signed)
    run(TOOLS / "zipalign", "-c", "-P", "16", "4", signed)
    # Preserve the previously verified file if any earlier build step failed.
    os.replace(signed, OUT)
    print(f"{OUT}\nsha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    if not PLATFORM.is_file() or not (TOOLS / "aapt2").is_file():
        raise SystemExit("Install Android SDK platforms;android-35 and build-tools;35.0.0, "
                         "then set ANDROID_SDK_ROOT to that SDK.")
    OUT.parent.mkdir(exist_ok=True)
    # Keep staging on the same filesystem as the final atomic rename.
    with tempfile.TemporaryDirectory(prefix=".apk-", dir=OUT.parent) as tmp:
        build(Path(tmp))
