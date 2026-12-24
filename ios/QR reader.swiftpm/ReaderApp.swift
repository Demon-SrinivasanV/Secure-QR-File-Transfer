import SwiftUI
import UIKit
import WebKit

@main
struct ReaderApp: App {
    var body: some Scene {
        WindowGroup {
            Reader()
                .ignoresSafeArea()
                .preferredColorScheme(.light) // the page is white, so the clock above it has to be black
        }
    }
}

struct Reader: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> ReaderController { ReaderController() }
    func updateUIViewController(_ controller: ReaderController, context: Context) {}
}

/// Shows the page of the QR reader, and does for it what a page in an app cannot do alone:
/// use the camera, and save files.
final class ReaderController: UIViewController {
    // Where the page believes it is. The app itself answers for this address.
    // Pages only get to use the camera if they come from "localhost" or over https.
    static let address = URL(string: "qr-reader://localhost/")!

    let settings = WKWebViewConfiguration()
    private(set) lazy var web = WKWebView(frame: .zero, configuration: settings)

    /// The file on its way from the page to the place the user chooses. The page never saves two at a time.
    private struct Saving {
        let name: String
        let answer: (Any?, String?) -> Void // tells the page whether it was saved
        var download: WKDownload?
        var picker: UIViewController? // where the user chooses the place
    }
    private var saving: Saving?

    /// Where the file waits until the user has chosen a place. Nothing else is ever in there.
    private let waitingRoom = FileManager.default.temporaryDirectory.appendingPathComponent("saving", isDirectory: true)

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .white
        UIApplication.shared.isIdleTimerDisabled = true // nobody touches the screen while it reads
        try? FileManager.default.removeItem(at: waitingRoom) // should the app have been ended while saving

        settings.setURLSchemeHandler(self, forURLScheme: Self.address.scheme!)
        settings.allowsInlineMediaPlayback = true
        settings.mediaTypesRequiringUserActionForPlayback = []
        settings.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "save")
        settings.userContentController.addUserScript(WKUserScript(source: Self.script, injectionTime: .atDocumentEnd, forMainFrameOnly: true))

        web.uiDelegate = self
        web.navigationDelegate = self
        web.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(web)
        let area = view.safeAreaLayoutGuide
        NSLayoutConstraint.activate([
            web.leadingAnchor.constraint(equalTo: area.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: area.trailingAnchor),
            web.topAnchor.constraint(equalTo: area.topAnchor),
            web.bottomAnchor.constraint(equalTo: view.bottomAnchor)
        ])
        web.load(URLRequest(url: Self.address))
    }

    // Runs in the page. Pages in an app have no downloads folder, so this tells the app first,
    // and then starts a download, which the app receives.
    private static let script = """
        SQ.saveFile = (file, name) => {
          const saved = webkit.messageHandlers.save.postMessage(name);
          const link = document.createElement('a'), url = URL.createObjectURL(file);
          link.href = url;
          link.download = name;
          link.click();
          return saved.finally(() => URL.revokeObjectURL(url));
        };
        """

    private func finishSaving(_ saved: Bool, problem: String? = nil) {
        guard let done = saving else { return }
        saving = nil
        done.answer(saved, nil)
        try? FileManager.default.removeItem(at: waitingRoom)
        if let problem = problem {
            let alert = UIAlertController(title: "The file was not saved", message: problem, preferredStyle: .alert)
            alert.addAction(UIAlertAction(title: "OK", style: .default))
            present(alert, animated: true)
        }
    }
}

// MARK: - The page

extension ReaderController: WKURLSchemeHandler {
    func webView(_ webView: WKWebView, start task: WKURLSchemeTask) {
        guard task.request.url == Self.address else {
            task.didFailWithError(URLError(.fileDoesNotExist))
            return
        }
        let data = Data(page.utf8) // from Page.swift
        task.didReceive(HTTPURLResponse(url: Self.address, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: [
            "Content-Type": "text/html; charset=utf-8", "Content-Length": String(data.count)
        ])!)
        task.didReceive(data)
        task.didFinish()
    }

    func webView(_ webView: WKWebView, stop task: WKURLSchemeTask) {}
}

extension ReaderController: WKNavigationDelegate {
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload {
            decisionHandler(.download)
        } else {
            decisionHandler(action.request.url == Self.address ? .allow : .cancel) // there is nowhere else to go
        }
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        saving?.download = download
        download.delegate = self
    }

    /// iOS ended the page, usually for lack of memory. Everything it read is stored, so just show it again.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        if presentedViewController == nil { // else the file is complete and only needs a place
            saving?.download?.cancel()
            finishSaving(false)
        }
        webView.load(URLRequest(url: Self.address))
    }
}

extension ReaderController: WKUIDelegate {
    /// The page wants to use the camera. iOS itself asks the user the first time.
    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin, initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType, decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(type == .camera ? .grant : .deny)
    }
}

// MARK: - Saving

extension ReaderController: WKScriptMessageHandlerWithReply {
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
        saving = Saving(name: message.body as? String ?? "file", answer: replyHandler)
    }
}

extension ReaderController: WKDownloadDelegate {
    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String, completionHandler: @escaping (URL?) -> Void) {
        guard let name = saving?.name else { return completionHandler(nil) }
        do {
            try? FileManager.default.removeItem(at: waitingRoom)
            try FileManager.default.createDirectory(at: waitingRoom, withIntermediateDirectories: true)
            completionHandler(waitingRoom.appendingPathComponent(name))
        } catch {
            completionHandler(nil)
            finishSaving(false, problem: error.localizedDescription)
        }
    }

    func downloadDidFinish(_ download: WKDownload) {
        guard let name = saving?.name else { return }
        // Moves the file to where the user wants it, for example into Files or iCloud Drive.
        let picker = UIDocumentPickerViewController(forExporting: [waitingRoom.appendingPathComponent(name)], asCopy: false)
        picker.delegate = self
        saving?.picker = picker
        // Some versions of iOS do not tell when this window is swiped away, and the page would wait
        // forever. So it cannot be swiped away, and if it is after all, the app hears of it.
        picker.isModalInPresentation = true
        present(picker, animated: true)
        picker.presentationController?.delegate = self
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        finishSaving(false, problem: error.localizedDescription)
    }
}

// iOS may report the same window twice, so these only listen to the current one.
extension ReaderController: UIDocumentPickerDelegate, UIAdaptivePresentationControllerDelegate {
    func documentPicker(_ controller: UIDocumentPickerViewController, didPickDocumentsAt urls: [URL]) {
        if controller == saving?.picker { finishSaving(true) }
    }

    func documentPickerWasCancelled(_ controller: UIDocumentPickerViewController) {
        if controller == saving?.picker { finishSaving(false) }
    }

    func presentationControllerDidDismiss(_ controller: UIPresentationController) {
        if controller.presentedViewController == saving?.picker { finishSaving(false) }
    }
}
