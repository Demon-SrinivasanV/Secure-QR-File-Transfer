#!/bin/sh
# Builds qr-reader.apk, the reader as an app for Android. The one in this folder is already
# built. This is only needed after a change.
#
#   ANDROID_HOME=/where/the/sdk/is ./build.sh
#
# Needs a JDK (17 or newer) and Google's Android SDK with one platform and the build tools.
# There is no Gradle, there are no libraries, and nothing is downloaded.
set -eu
cd "$(dirname "$0")"
: "${ANDROID_HOME:?Set ANDROID_HOME to the folder of the Android SDK}"
tools=$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -n 1)
platform=$(ls -d "$ANDROID_HOME"/platforms/* | sort -V | tail -n 1)/android.jar

rm -rf build
mkdir -p build/assets build/classes
cp ../qr-reader.html save.js build/assets/

"$tools/aapt2" compile --dir res -o build/res.zip
"$tools/aapt2" link -I "$platform" --manifest AndroidManifest.xml -A build/assets \
  --min-sdk-version 24 --target-sdk-version 36 -o build/app.apk build/res.zip
javac --release 8 -Xlint:-options -classpath "$platform" -d build/classes java/app/qrfiletransfer/reader/*.java
"$tools/d8" --release --min-api 24 --lib "$platform" --output build build/classes/app/qrfiletransfer/reader/*.class
(cd build && zip -q -X app.apk classes.dex)
"$tools/zipalign" -f 4 build/app.apk build/aligned.apk

# Android only installs a new version over an old one if both are signed with the same key.
# So keep signing-key.p12 somewhere safe, and never publish it: git ignores it.
if [ ! -f signing-key.p12 ]; then
  keytool -genkeypair -keystore signing-key.p12 -storetype PKCS12 -storepass qr-reader -alias reader \
    -keyalg EC -groupname secp256r1 -validity 20000 -dname "CN=QR reader"
fi
"$tools/apksigner" sign --ks signing-key.p12 --ks-pass pass:qr-reader --v4-signing-enabled false \
  --out qr-reader.apk build/aligned.apk
"$tools/apksigner" verify --min-sdk-version 24 qr-reader.apk
rm -rf build
ls -l qr-reader.apk
