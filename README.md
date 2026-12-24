<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/flags-night.svg">
  <img src="docs/flags-day.svg" alt="Animation: signal flags spell the name Secure QR File Transfer. They turn over, and each one shows a numbered QR code. A phone reads all twenty codes, and a picture of a lighthouse appears on it.">
</picture>

# Secure QR File Transfer

**Get files off a computer that is not connected to anything, by filming its screen.**

Some computers are kept away from every network on purpose. This tool gets files out of them without plugging anything in: no cable, no USB stick, no internet. The file leaves the computer as light from its screen, in the form of QR codes, and a phone films them.

<details>
<summary>The flags above carry a real file. Catch it.</summary>
<br>

1. [Download the ZIP file](../../archive/refs/heads/main.zip), unpack it, and open `qr-reader.html` with a double click.
2. Take a screenshot of the flags while all twenty codes are showing. If you are not quick enough, use [this picture, which holds still](docs/flags-still.png).
3. Paste it into the page, or drop it there. Press **Save file**, and you have a picture that came to you as light.

</details>

<a href="#the-idea"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-i-night.svg"><img src="docs/flags/line-i-day.svg" width="100" alt="The idea"></picture></a><a
href="#what-you-need"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-w-night.svg"><img src="docs/flags/line-w-day.svg" width="100" alt="What you need"></picture></a><a
href="#step-by-step"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-s-night.svg"><img src="docs/flags/line-s-day.svg" width="100" alt="Step by step"></picture></a><a
href="#the-phone-app"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-a-night.svg"><img src="docs/flags/line-a-day.svg" width="100" alt="The phone app"></picture></a><a
href="#when-codes-are-missing"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-m-night.svg"><img src="docs/flags/line-m-day.svg" width="100" alt="When codes are missing"></picture></a><a
href="#how-long-it-takes"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-h-night.svg"><img src="docs/flags/line-h-day.svg" width="100" alt="How long it takes"></picture></a><a
href="#questions-and-answers"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-q-night.svg"><img src="docs/flags/line-q-day.svg" width="100" alt="Questions and answers"></picture></a><a
href="#for-technical-readers"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/flags/line-t-night.svg"><img src="docs/flags/line-t-day.svg" width="100" alt="For technical readers"></picture></a>

## The idea<a href="#the-idea"><img align="left" width="30" src="docs/flags/i.svg" alt=""></a>

For centuries, ships have talked across open water without a wire. One hoists flags, the other reads them from afar.

Now imagine that a ship wants to send a picture. It cuts the picture into pieces, numbers them, and hoists one after the other. On the other ship somebody films this, and puts the pieces together by their numbers.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/ships-night.svg">
  <img src="docs/ships-day.svg" alt="Animation: two ships with open water between them. A picture on the first sail is cut into twelve numbered pieces. Each piece is hoisted as a QR code, a sailor on the other ship films it, and the pieces come together again on the second sail.">
</picture>

This tool does the same with files. The flags are QR codes: patterns of small black and white squares that a camera can read. Each code carries one piece of the file together with its number. So it does not matter in which order the pieces arrive, and it is always clear which ones are missing.

It works with any kind of file: documents, pictures, videos, ZIP files, programs.

## What you need<a href="#what-you-need"><img align="left" width="30" src="docs/flags/w.svg" alt=""></a>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/stations-night.svg">
  <img src="docs/stations-day.svg" alt="Animation: the isolated computer shows one screen of QR codes after the other, and a phone films them. Then the film goes to your own computer, a map of all codes fills up, and the file is there.">
</picture>

- **The isolated computer** needs a web browser and the file `qr-maker.html`. This page shows your file as QR codes.
- **The phone** films them. A webcam or a screen recorder works too.
- **Your own computer** needs a web browser and the file `qr-reader.html`. This page turns the film back into your file.

**[Download the ZIP file](../../archive/refs/heads/main.zip)** and unpack it. The two pages are all you need from it. There is nothing to install, and neither page needs the internet. They are made for Windows, macOS and Linux alike.

`qr-maker.html` has to be brought to the isolated computer once, in the way files normally get there.

Or let the phone do more than film: with [the app](#the-phone-app), it reads the codes itself and saves the file. Then you need neither a film nor a second computer.

> [!IMPORTANT]
> Only move files that you are allowed to take off that computer.

## Step by step<a href="#step-by-step"><img align="left" width="30" src="docs/flags/s.svg" alt=""></a>

Try it with a small file first. After a minute you know whether your phone and your screen get along.

### 1. Show the codes on the isolated computer

![Animation of the QR maker: a file is chosen, the codes are made, and Play shows one screen of codes after the other](docs/maker.gif)

*Slowed down. In reality, six screens are shown every second.*

<img align="right" width="400" src="docs/maker-form.png" alt="The form of the QR maker, with the numbers 1 to 4 next to its parts">

Open `qr-maker.html` with a double click and fill in the form.

1. **File.** Click here to choose your file, or drop it here.
2. **Password.** You can leave this empty. But then anyone who films the screen, or finds your film, has the file.
3. **What will record this screen?** For a phone, keep the first choice. The time on the right tells you how long your file will take.
4. **Make QR codes.** The first codes appear. Nothing moves yet, so there is time to set up the phone.

<br clear="right">

### 2. Film the screen

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/filming-night.svg">
  <img src="docs/filming-day.svg" alt="Good: the phone is held sideways and close, so that the screen fills the picture. Bad: too far away, a lamp reflected in the screen, or the phone held upright.">
</picture>

At sea, the striped flag means yes, and the checkered one means no.

1. Press **Full screen** and point the phone at the screen. A stand is best.
2. Start filming, and only then press **Play**.
3. Keep filming until the number in the corner says **pass 2**. Everything has then been shown once.

These are the controls below the codes:

![The controls below the codes, with the numbers 1 to 6, and the settings opened](docs/maker-bar.png)

1. **The numbers** of the codes you see, and how many there are in total.
2. **Play** starts and pauses. **Back** and **Next** go one screen at a time.
3. **Per second** is the number of screens shown each second. Choose fewer if many codes are missed.
4. **Show only** repeats just the codes that are [still missing](#when-codes-are-missing).
5. **Settings** has bigger codes, for when the reader struggles.
6. **Full screen** gives the codes as much room as possible.

### 3. Get the file back on your own computer

![Animation of the QR reader: a film from the phone is opened, a map of all codes fills up, and the complete file is saved](docs/reader.gif)

1. Copy the film from the phone to your computer, as you would with any other video.
2. Open `qr-reader.html` with a double click and drop the film on it.
3. When it says **Complete**, press **Save file**.

"Every byte was checked" means that the file is exactly the same as the original. A damaged file is never offered for saving.

<img align="right" width="400" src="docs/password.png" alt="The QR reader says that the file is encrypted and asks for the password">

If you chose a password, the reader asks for it.

Without a password, treat the film like the file itself, and delete it when you are done.

<br clear="right">

### Without a film: use a camera directly

If your own computer has a camera that can see the other screen, you do not need to film. Press **Start camera** in the reader. [The app](#the-phone-app) does the same on a phone.

![Animation of the QR reader with a camera: yellow while a lamp hides some codes, then a green flash for every screen that was read](docs/live-camera.gif)

The frame around the picture tells you how it is going:

| Black | Yellow | Green |
|---|---|---|
| ![Black frame: Looking for QR codes](docs/frame-black.png) | ![Yellow frame: 4 of 8 codes on this screen read. Hold still.](docs/frame-yellow.png) | ![Green frame: Codes 1 to 8 read. Show the next.](docs/frame-green.png) |
| No codes have been found yet. | Some codes on the screen cannot be read yet. Hold still, move closer, or turn off the lamp. | Every code on the screen has been read. Go on to the next screen. |

Each time a screen is done, the green frame flashes and you hear a beep. Then press **Next** on the isolated computer. You can also press **Play** there and let it run.

## The phone app<a href="#the-phone-app"><img align="left" width="30" src="docs/flags/a.svg" alt=""></a>

The QR reader is also an app, for phones and tablets. It reads the codes while you point it at the screen, tells you at once if one is missing, and saves the file.

![Animation of the app on a phone held sideways: Start camera is pressed, the phone flashes green for every screen it has read, and the complete file is saved](docs/app.gif)

On the isolated computer, everything stays [as described above](#1-show-the-codes-on-the-isolated-computer): make the codes and press **Full screen**. Then press **Start camera** in the app, point the phone at the screen, and press **Play** on the isolated computer. When the app says that all codes are in, press **Stop** and save the file.

Films and screenshots can be opened in the app as well.

<details>
<summary><b>Install it on Android</b></summary>
<br>

You need Android 7 or newer.

1. On the phone, open [qr-reader.apk](android/qr-reader.apk) and download it. You can also copy it there from a computer. It is in the folder `android`.
2. Tap the downloaded file. Android asks whether you want to allow apps from this source. Allow it, and press **Install**.
3. Google Play Protect may warn you, because it has never seen this app. Press **More details**, then **Install anyway**.

The app asks for the camera and nothing else. It does not have the permission to use the internet, so Android itself makes sure that nothing leaves the phone.

From 2027, Google wants phones to ask for one more step before they accept apps like this one: a restart and a wait of 24 hours, once per phone. [Google explains it here.](https://developer.android.com/developer-verification/guides/faq)

</details>

<details>
<summary><b>Install it on an iPhone or iPad</b></summary>
<br>

Apple does not let you install an app by tapping a file. There are two other ways.

**As a web app.** This needs no Mac, but somebody has to put the folder `web-app` on a web server with https, for example on GitHub Pages. Then, on the iPhone:

1. Open the address in Safari.
2. Press the share button, then **Add to Home Screen**.
3. Start it from the home screen once while you are online. After that it also works without the internet.

**As a real app.** This needs a Mac with Xcode, which is free in the App Store:

1. Open the folder `ios/QR reader.swiftpm` with a double click.
2. Connect the iPhone or iPad with a cable, and choose it at the top of the window.
3. Under **Signing & Capabilities**, choose your own name as the team. A normal Apple Account is enough.
4. Press the ▶ button. The first time, the iPhone wants you to turn on **Developer Mode** (Settings, Privacy & Security) and to trust yourself as the developer (Settings, General, VPN & Device Management).

With a normal account, the app works for 7 days and then has to be installed again in the same way. With a paid developer account it works for a year. On an iPad, Apple's app Swift Playground can also open the folder, without a Mac.

</details>

> [!NOTE]
> The Android app was tested on virtual phones, and the iPhone app only as a program on a Mac. See [what has been tested](#what-has-been-tested).

## When codes are missing<a href="#when-codes-are-missing"><img align="left" width="30" src="docs/flags/m.svg" alt=""></a>

Sometimes a code gets lost. The film was blurred, a lamp was in the way or, out at sea, a gull took it. This is normal, and you do not have to start again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/gulls-night.svg">
  <img src="docs/gulls-day.svg" alt="Animation: a gull carries off one of ten codes, and the spare code takes its place. Then gulls carry off three codes. The spare replaces one of them, and the other two are shown again.">
</picture>

There is one spare for every ten codes, and a spare can replace any code near it. So a few missed codes usually repair themselves. If too many were missed, the reader tells you which ones to show again.

The missed codes are red, and their numbers are listed below. Type them into **Show only** on the isolated computer, film once more, and open the second film too:

![Animation: the reader shows codes 17 to 24 in red, the numbers are typed into Show only on the QR maker, and a second film completes the file](docs/missed-codes.gif)

The reader may say that it needs "at least 4 of these". The spares then make up for the rest, so the file is often complete before every listed code has been shown.

You can add as many films as you like, in any order, even days later. The reader remembers what it has.

## How long it takes<a href="#how-long-it-takes"><img align="left" width="30" src="docs/flags/h.svg" alt=""></a>

| Size of the file | Phone or webcam | Phone filming in 4K, or a screen recorder |
|---|---|---|
| 1 MB | 35 seconds | 9 seconds |
| 10 MB | 6 minutes | 1½ minutes |
| 100 MB | 58 minutes | 15 minutes |
| 1 GB | 9.6 hours | 2.5 hours |

These times are calculated, for a screen with 1920 × 1080 pixels and for files that are already compressed, such as photos, videos and ZIP files. Texts and tables are usually much faster. The QR maker shows the time for your own file and screen before you start.

Gigabytes are possible, but plan for hours. Film in several parts, or use a camera directly.

<details>
<summary>Times for a 4K screen (3840 × 2160)</summary>
<br>

| Size of the file | Phone or webcam | Phone filming in 4K | Screen recorder |
|---|---|---|---|
| 1 MB | 35 seconds | 6 seconds | 2 seconds |
| 100 MB | 58 minutes | 10 minutes | 3 minutes |
| 1 GB | 9.6 hours | 1.7 hours | 32 minutes |

</details>

## Questions and answers<a href="#questions-and-answers"><img align="left" width="30" src="docs/flags/q.svg" alt=""></a>

<details>
<summary><b>Is anything ever connected to the isolated computer?</b></summary>
<br>

No. The camera only looks at its screen.

</details>

<details>
<summary><b>Is my file sent over the internet?</b></summary>
<br>

No. Everything happens on your own devices. Both pages even tell the browser to refuse any connection.

</details>

<details>
<summary><b>Can someone else read my film?</b></summary>
<br>

With a password, only if they know it, so choose a long one, such as several unrelated words. Without a password, yes.

</details>

<details>
<summary><b>Many codes are missed. What can I do?</b></summary>
<br>

Look at the [pictures on filming](#2-film-the-screen) again: hold the phone sideways, let the screen fill the picture, and avoid lamps. A stand and filming in 4K help a lot. If it is still not enough, choose fewer screens per second, or press **Bigger codes** in the settings. Bigger codes get new numbers, so the reader then starts over.

</details>

<details>
<summary><b>The reader cannot open my film.</b></summary>
<br>

Many phones film in a format called HEVC, which some browsers cannot play. Try Chrome or Edge. On Windows, it also depends on the graphics card. If that does not help, or if you use Linux, film again in H.264: on an iPhone choose Settings, Camera, Formats, **Most Compatible**. On other phones, turn off HEVC in the settings of the camera app.

</details>

<details>
<summary><b>Is there anything special about Linux?</b></summary>
<br>

Two things. The Firefox and Chromium that come with Ubuntu can only open files inside your home folder, so put the pages there. And Firefox needs the package `ffmpeg` to open films from a phone.

</details>

<details>
<summary><b>Does the isolated computer need a modern browser?</b></summary>
<br>

No. The QR maker works in browsers from 2017 on, and even in Internet Explorer 11, which older Windows servers still have. If that one asks, choose **Allow blocked content**. Only the reader needs a current browser.

</details>

<details>
<summary><b>I closed the QR maker before everything was read.</b></summary>
<br>

Open it again and choose **Continue an earlier transfer**. Pick the same file, enter the same password, and type in the resume code. The reader shows it under "The QR maker was closed?".

</details>

<details>
<summary><b>I closed the reader.</b></summary>
<br>

Open it again in the same browser. Everything it has read is still there, until you press **Remove**.

</details>

<details>
<summary><b>Can the phone do all of it, without a second computer?</b></summary>
<br>

Yes, with [the app](#the-phone-app). Simply opening `qr-reader.html` on the phone is not enough, because phones only allow the camera on pages from an https server.

</details>

<details>
<summary><b>Are the pictures on this page real?</b></summary>
<br>

The two pages are real, and so are all the codes. The ships, gulls, rooms and lamps around them are drawn. The recording of the app shows the page inside it, in a browser window of the size of a phone.

</details>

## For technical readers<a href="#for-technical-readers"><img align="left" width="30" src="docs/flags/t.svg" alt=""></a>

### Security

- With a password, the content, name and size of the file are encrypted with AES-256-GCM. The key comes from the password through PBKDF2-HMAC-SHA-256 with 600,000 rounds and a random salt. The number of codes still gives away roughly how large the file is.
- Every code has a checksum, every block of the file is checked again, and in the end the SHA-256 of the whole file must match. A file is only offered for saving if all of it is correct.
- Both pages carry a policy that makes the browser refuse any network connection from them. The Android app lacks the permission to use the internet as well, and the iPhone app opens nothing but the page built into it. The web app may only fetch its own files from the server it came from.
- The reader keeps received data in the browser's storage on your device until you press **Remove**. It stays encrypted there if a password was used.
- The encryption is implemented in this repository, because browsers offer theirs only to pages they consider secure, which an application on an isolated network often is not. Only the step from the password to the key is left to the browser if it offers that. The key is the same either way, but the browser is faster. The tests compare all of it with OpenSSL. It has not been audited by anyone else.

### What the reader accepts

- **Videos.** MP4 and MOV from phones and screen recorders are decoded directly, which is faster than playing them. Other videos are played, if the browser can. Record at full size, not scaled down. Screen recordings from about 6 Mbit/s upwards were read completely in tests.
- **Live camera.** Browsers allow this for pages opened from a file or over https. If a camera stops sending pictures, the reader starts it again by itself.
- **A window on the same computer,** such as a remote desktop, with **Watch a window**.
- **Photos and screenshots,** dropped, opened or pasted. HEIC photos only open in Safari.
- **Text from another scanner app.** The codes contain plain text, one line each. Paste the lines, or open a TXT or CSV file.

### Building the QR maker into another web application

The simplest way is an `<iframe>` with `qr-maker.html`.

To make it part of a page, load `src/maker.css` and the scripts listed in `src/maker.html`, in that order. They are plain ES5 without any build step, and add a single global name, `SQ`.

```js
// `file` is optional: a File or Blob that your application wants to send
var close = SQ.mountMaker(document.getElementById('maker'), file);

close(); // takes it away again
```

For an interface of your own, `src/transfer.js` explains how to get the text of each code, and `SQ.qrEncode` turns it into a QR code.

### How it works inside

Both pages are written in JavaScript, HTML and CSS. They use no packages, no server and no compiled code, so they do not depend on the type of processor.

1. The file is split into blocks of 256 KB. Each is compressed if that makes it smaller, then encrypted or given a checksum. Blocks are made when they are needed, so large files are never held in memory.
2. The result is cut into equal chunks, one per code. Every 128 chunks form a group, and each group gets spare codes (a Reed-Solomon erasure code). Any 128 codes of a group are enough to rebuild it.
3. The codes of 16 groups take turns, so losing a moment of video costs each group only a few codes.
4. Each code is a line of text with its number, the total, its place on the screen, the transfer it belongs to, the data in Base41, and a CRC-32. `src/transport.js` describes the format.
5. In every pass, a code appears at another place on the screen. So if a lamp hides one corner, the codes that were behind it in the first pass can be read in the second.

| Part | Files in `src/` |
|---|---|
| Both pages | `bytes.js`, `crypto.js`, `deflate.js`, `gf256.js`, `transport.js`, `container.js`, `transfer.js`, `qr-common.js` |
| QR maker | `qr-encode.js`, `maker.js`, `maker.css`, `maker.html` |
| QR reader | `mp4.js`, `pictures.js`, `qr-decode.js`, `readers.js`, `incoming.js`, `store.js`, `unseal.js`, `reader.js`, `reader.css`, `reader.html` |
| Web app | `web-app.js`, which keeps it on the device |

After a change, `node build.js` puts the two pages together again, and `node --test test/` runs the tests. Both only need Node.js itself.

The apps are thin shells around `qr-reader.html`. They let the page use the camera and save files, and use no libraries either:

| Folder | What is in it | After a change of the page |
|---|---|---|
| `android/` | One class in Java, and the finished `qr-reader.apk` | `android/build.sh`, with a JDK and Google's Android SDK |
| `ios/` | One file in Swift, and the page as `Page.swift` | `node build.js`, then install it again with Xcode |
| `web-app/` | The page with an icon, ready for a web server | `node build.js`, then upload the folder again |

Android accepts a new version of an app only if it is signed with the same key as the old one. That key is not in this repository. `build.sh` makes a new one if it finds none, and then the old app has to be removed from the phone first, along with everything it has read.

### What has been tested

- Complete transfers from the QR maker's screen to the saved file, by screenshots, screen recordings and a simulated camera, with and without a password: in Chrome and Firefox, on a Mac with an Apple processor, and on Linux and Windows 11 with an x86 processor. On Windows in Edge as well.
- Simulated phone videos in H.264 and HEVC, up to 4K, with blur, noise, shaking, a lamp in front of some codes, and frames caught halfway through a change. Also films made by the encoder of Windows, and films that are damaged.
- The flags at the top of this page: screenshots of them, in light and dark mode, pasted into the reader give back the picture they carry. A simulated phone camera read all twenty codes as well.
- Screens that are scaled from 67% to 300%, as laptops often are.
- The reader and the QR maker in WebKit, the engine of Safari.
- Older browsers: the QR maker in the engine of Internet Explorer 11 and in Chromium 60 from 2017, and the reader in Chromium 70 from 2018.
- The Android app on virtual phones: with Android 16 and a film in place of the camera, and with Android 11 by opening a film and pictures.
- The iPhone app as a program on a Mac, without the camera: opening films, saving, and files of 400 MB.
- Files up to 1.2 GB through the reader's storage and checks. Their codes were handed over as text rather than filmed.

Not tried yet: a real phone in front of a real screen, the camera in Safari, and a real iPhone or iPad.

### The earlier version

This project began as a Python script. Its codes have a different format, which the reader does not understand. If you still have some, get the script from the history of this repository:

```bash
git show a936c07:Secure_QR_File_Transfer.py > Secure_QR_File_Transfer.py
```

### License

You may use, change and share all of this under the [MIT License](LICENSE).

<br>

<a href="#secure-qr-file-transfer"><img src="docs/flags/uw.svg" width="150" alt="Signal flags U and W"></a>

At sea, these two flags together mean: I wish you a pleasant voyage.
