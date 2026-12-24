// swift-tools-version: 5.6

// The QR reader as an app for iPhone and iPad. Open this folder in Xcode on a Mac, or in
// Swift Playgrounds on an iPad.

import PackageDescription
import AppleProductTypes

let package = Package(
    name: "QR reader",
    platforms: [
        .iOS("15.2")
    ],
    products: [
        .iOSApplication(
            name: "QR reader",
            targets: ["AppModule"],
            bundleIdentifier: "app.qrfiletransfer.reader",
            displayVersion: "1.0",
            bundleVersion: "1",
            appIcon: .asset("AppIcon"),
            accentColor: .presetColor(.green),
            supportedDeviceFamilies: [
                .pad,
                .phone
            ],
            supportedInterfaceOrientations: [
                .portrait,
                .landscapeRight,
                .landscapeLeft,
                .portraitUpsideDown(.when(deviceFamilies: [.pad]))
            ],
            capabilities: [
                .camera(purposeString: "The camera reads the QR codes. Its pictures never leave this device."),
                .microphone(purposeString: "Only if you film the codes from within this app, iOS records sound as well. It is not used.")
            ]
        )
    ],
    targets: [
        .executableTarget(
            name: "AppModule",
            path: "."
        )
    ]
)
