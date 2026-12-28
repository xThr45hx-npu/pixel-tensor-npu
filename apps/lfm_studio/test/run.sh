#!/usr/bin/env bash
# The downloader's test, on any PC with a JDK (17 or newer). No phone, no real model.
set -e
cd "$(dirname "$0")"; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
curl -sSfL https://repo.maven.apache.org/maven2/org/json/json/20240303/json-20240303.jar -o "$T/json.jar"    # Android has these classes built in
javac -nowarn -cp "$T/json.jar" -d "$T/out" ../app/src/main/java/io/github/xthr45hx/lfmstudio/ModelFiles.java io/github/xthr45hx/lfmstudio/ModelFilesTest.java
java -cp "$T/json.jar:$T/out" io.github.xthr45hx.lfmstudio.ModelFilesTest
