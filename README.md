# Secure QR File Transfer

Get files off a computer that is not connected to anything, by filming its screen.

![Animation: an isolated computer shows a file as numbered QR codes, a phone films them, and your own computer rebuilds the file from the film](docs/how-it-works.svg)

Some computers are kept away from every network on purpose. This tool gets files out of them without plugging anything in: no cable, no USB stick, no internet. The file leaves the computer as light from its screen, in the form of QR codes, and a phone films them.

It works with any kind of file: documents, pictures, videos, ZIP files, programs.

- [The idea](#the-idea)
- [What you need](#what-you-need)
- [Step by step](#step-by-step)
- [When codes are missing](#when-codes-are-missing)
- [How long it takes](#how-long-it-takes)
- [Questions and answers](#questions-and-answers)
- [For technical readers](#for-technical-readers)

## The idea

Imagine you want to give a picture to a friend in the house across the street, but you cannot leave your room. You cut the picture into pieces, number them, and hold them up at the window one after the other. Your friend films this, and later puts the pieces together by their numbers.

![Animation: a picture is cut into twelve numbered pieces, each piece becomes a QR code, and the numbers put the pieces back in order](docs/pieces.svg)

This tool does the same with files. A QR code is a pattern of small black and white squares that a camera can read. Each code carries one piece of the file together with its number. So it does not matter in which order the pieces arrive, and it is always clear which ones are missing.

## What you need

| Where | What |
|---|---|
| The isolated computer | A web browser and the file `qr-maker.html`. This page shows your file as QR codes. |
| In front of its screen | A phone that films. A webcam or a screen recorder works too. |
| Your own computer | A web browser and the file `qr-reader.html`. This page turns the film back into your file. |

There is nothing to install, and neither page needs the internet. To get them, press the green **Code** button at the top of this page, then **Download ZIP**, and unpack it. The two pages are all you need from it.

`qr-maker.html` has to be brought to the isolated computer once, in the way files normally get there.

> [!IMPORTANT]
> Only move files that you are allowed to take off that computer.

## Step by step

Try it with a small file first. After a minute you know whether your phone and your screen get along.

### 1. Show the codes on the isolated computer

![Animation of the QR maker: a file is chosen, the codes are made, and Play shows one screen of codes after the other](docs/maker.gif)

*Slowed down. In reality, six screens are shown every second.*

Open `qr-maker.html` with a double click and fill in the form:

<img src="docs/maker-form.png" width="628" alt="The form of the QR maker, with the numbers 1 to 4 next to its parts">

1. **File.** Click here to choose your file, or drop it here.
2. **Password.** You can leave this empty. But then anyone who films the screen, or finds your film, has the file.
3. **What will record this screen?** For a phone, keep the first choice. The time on the right tells you how long your file will take.
4. **Make QR codes.** The first codes appear. Nothing moves yet, so there is time to set up the phone.

### 2. Film the screen

![Good: the phone is held sideways and close, so that the screen fills the picture. Bad: too far away, a lamp reflected in the screen, or the phone held upright](docs/filming.svg)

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

If you chose a password, the reader asks for it:

<img src="docs/password.png" width="454" alt="The QR reader says that the file is encrypted and asks for the password">

Without a password, treat the film like the file itself, and delete it when you are done.

### Without a film: use a camera directly

If your own computer has a camera that can see the other screen, you do not need to film. Press **Start camera** in the reader. The frame around the picture tells you how it is going:

| Black | Yellow | Green |
|---|---|---|
| ![Black frame: Looking for QR codes](docs/frame-black.png) | ![Yellow frame: 11 of 15 codes on this screen read. Hold still.](docs/frame-yellow.png) | ![Green frame: Codes 1 to 15 read. Show the next.](docs/frame-green.png) |
| No codes have been found yet. | Some codes on the screen cannot be read yet. Hold still, move closer, or turn off the lamp. | Every code on the screen has been read. Go on to the next screen. |

Each time a screen is done, the green frame flashes and you hear a beep. Then press **Next** on the isolated computer. You can also press **Play** there and let it run.

![Animation of the QR reader with a camera: yellow while a lamp hides some codes, then a green flash for every screen that was read](docs/live-camera.gif)

## When codes are missing

This is normal, and you do not have to start again. A few missed codes usually repair themselves, because there is one spare for every ten codes, and a spare can replace any code near it. If too many were missed, the reader tells you which ones to show again.

![Animation: a single missed code is replaced by a spare. When more are missed, the reader lists the number, it is typed into Show only, and filmed again](docs/spare-codes.svg)

This is how it looks. The missed codes are red, and their numbers are listed below. Type them into **Show only** on the isolated computer, film once more, and open the second film too:

![Animation: the reader shows codes 31 to 45 in red, the numbers are typed into Show only on the QR maker, and a second film completes the file](docs/missed-codes.gif)

The reader may say that it needs "at least 7 of these". The spares then make up for the rest, so the file is often complete before every listed code has been shown.

You can add as many films as you like, in any order, even days later. The reader remembers what it has.

## How long it takes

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

| Size of the file | Phone or webcam | Phone filming in 4K | Screen recorder |
|---|---|---|---|
| 1 MB | 35 seconds | 6 seconds | 2 seconds |
| 100 MB | 58 minutes | 10 minutes | 3 minutes |
| 1 GB | 9.6 hours | 1.7 hours | 32 minutes |

</details>

## Questions and answers

**Is anything ever connected to the isolated computer?**
No. The camera only looks at its screen.

**Is my file sent over the internet?**
No. Everything happens on your two computers. Both pages even tell the browser to refuse any connection.

**Can someone else read my film?**
With a password, only if they know it, so choose a long one, such as several unrelated words. Without a password, yes.

**Many codes are missed. What can I do?**
Look at the [pictures on filming](#2-film-the-screen) again: hold the phone sideways, let the screen fill the picture, and avoid lamps. A stand and filming in 4K help a lot. If it is still not enough, choose fewer screens per second, or press **Bigger codes** in the settings. Bigger codes get new numbers, so the reader then starts over.

**The reader cannot open my film.**
Try Chrome or Edge. On an iPhone, choose Settings, Camera, Formats, **Most Compatible**, and film again.

**I closed the QR maker before everything was read.**
Open it again and choose **Continue an earlier transfer**. Pick the same file, enter the same password, and type in the resume code. The reader shows it under "The QR maker was closed?".

**I closed the reader.**
Open it again in the same browser. Everything it has read is still there, until you press **Remove**.

**Can the phone do all of it, without a computer?**
Not simply by opening the page, because phones only allow the camera on pages from an https server. Filming, and opening the film on a computer, always works.

**Are the pictures on this page real?**
The two pages in them are real, and so are the codes. The rooms, phones and lamps around them are drawn.

## For technical readers

### Security

- With a password, the content, name and size of the file are encrypted with AES-256-GCM. The key comes from the password through PBKDF2-HMAC-SHA-256 with 600,000 rounds and a random salt. The number of codes still gives away roughly how large the file is.
- Every code has a checksum, every block of the file is checked again, and in the end the SHA-256 of the whole file must match. A file is only offered for saving if all of it is correct.
- Both pages carry a policy that makes the browser refuse any network connection from them.
- The reader keeps received data in the browser's storage on your device until you press **Remove**. It stays encrypted there if a password was used.
- The encryption is implemented in this repository, because browsers offer theirs only to pages they consider secure, which an application on an isolated network often is not. The tests compare it with OpenSSL. It has not been audited by anyone else.

### What the reader accepts

- **Videos.** MP4 and MOV from phones and screen recorders are decoded directly, which is faster than playing them. Other videos are played, if the browser can. Record at full size, not scaled down. Screen recordings from about 6 Mbit/s upwards were read completely in tests.
- **Live camera.** Browsers allow this for pages opened from a file or over https.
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

| Part | Files in `src/` |
|---|---|
| Both pages | `bytes.js`, `crypto.js`, `deflate.js`, `gf256.js`, `transport.js`, `container.js`, `transfer.js`, `qr-common.js` |
| QR maker | `qr-encode.js`, `maker.js`, `maker.css`, `maker.html` |
| QR reader | `mp4.js`, `pictures.js`, `qr-decode.js`, `readers.js`, `incoming.js`, `store.js`, `unseal.js`, `reader.js`, `reader.css`, `reader.html` |

After a change, `node build.js` puts the two pages together again, and `node --test test/` runs the tests. Both only need Node.js itself.

### What has been tested

- Complete transfers in Chrome from the QR maker's screen to the saved file, by screenshots, screen recordings and a simulated camera, with and without a password.
- Simulated phone videos in H.264 and HEVC, up to 4K, with blur, noise, shaking and frames caught halfway through a change.
- The reader and the QR maker in WebKit, the engine of Safari.
- Files up to 1.2 GB through the reader's storage and checks. Their codes were handed over as text rather than filmed.

Not tried yet: a real phone in front of a real screen, Firefox, the camera in Safari, and processors other than an Apple M2. The QR maker avoids newer browser features so that it should also run in old browsers, and works in Chrome with those features removed.

### The earlier version

This project began as a Python script. Its codes have a different format, which the reader does not understand. If you still have some, get the script from the history of this repository:

```bash
git show a936c07:Secure_QR_File_Transfer.py > Secure_QR_File_Transfer.py
```
