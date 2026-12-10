"""Download Ridge Detection 1.4.1 and ImageJ, apply one bug fix, and compile the batch driver.

Run once:  python build_ridge_detection.py      (needs a Java JDK >= 8 with javac on the PATH)

Bug fix in Link.java (ij-ridgedetection 1.4.1, line 1161): the loop condition read
junc[i + k] before checking that i + k is inside the array, which can crash with an
ArrayIndexOutOfBoundsException. The bounds check is moved first. Where the original does not
crash, the output is unchanged.
"""
import os
import subprocess
import urllib.request
import zipfile

from fibre_diameter import CLASSPATH, HERE

SCIJAVA = "https://maven.scijava.org/content/groups/public"
JARS = {
    "ij_ridge_detect-1.4.1.jar": f"{SCIJAVA}/de/biomedical-imaging/imagej/ij_ridge_detect/1.4.1/ij_ridge_detect-1.4.1.jar",
    "ij_ridge_detect-1.4.1-sources.jar": f"{SCIJAVA}/de/biomedical-imaging/imagej/ij_ridge_detect/1.4.1/ij_ridge_detect-1.4.1-sources.jar",
    "ij-1.54p.jar": f"{SCIJAVA}/net/imagej/ij/1.54p/ij-1.54p.jar",
    "commons-lang3-3.17.0.jar": "https://repo1.maven.org/maven2/org/apache/commons/commons-lang3/3.17.0/commons-lang3-3.17.0.jar",
}
LINK_JAVA = "de/biomedical_imaging/ij/steger/Link.java"
BUG = "for (k = 0; junc[(i + k)].cont1 == j && i + k < num_junc; k++)"
FIX = "for (k = 0; i + k < num_junc && junc[(i + k)].cont1 == j; k++)"


def main():
    lib, src, classes = (os.path.join(HERE, d) for d in ("lib", "build/src", "build/classes"))
    for d in (lib, src, classes):
        os.makedirs(d, exist_ok=True)
    for name, url in JARS.items():
        if not os.path.exists(os.path.join(lib, name)):
            print("downloading", name)
            urllib.request.urlretrieve(url, os.path.join(lib, name))

    with zipfile.ZipFile(os.path.join(lib, "ij_ridge_detect-1.4.1-sources.jar")) as z:
        code = z.read(LINK_JAVA).decode("utf-8")
    if code.count(BUG) != 1:
        raise SystemExit("Link.java does not contain the expected line; wrong plugin version?")
    link_path = os.path.join(src, LINK_JAVA)
    os.makedirs(os.path.dirname(link_path), exist_ok=True)
    with open(link_path, "w", encoding="utf-8") as fh:
        fh.write(code.replace(BUG, FIX))

    # The patched Link.class lands in build/classes, which comes first on the classpath.
    subprocess.run(["javac", "-nowarn", "-encoding", "UTF-8", "-cp", CLASSPATH, "-d", classes,
                    link_path, os.path.join(HERE, "java", "RDDriver.java")], check=True)
    print("built", classes)


if __name__ == "__main__":
    main()
