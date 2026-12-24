package app.qrfiletransfer.reader;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Insets;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.DocumentsContract;
import android.util.Base64;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Arrays;
import java.util.Collections;

/**
 * Shows the page of the QR reader, and does for it what a page in an app cannot do alone:
 * use the camera, open files, and save files.
 */
public final class MainActivity extends Activity {
    // Where the page believes it is. This address cannot exist, and the app answers for it.
    // Cameras are only available to pages with an address that starts with https.
    private static final String PAGE = "https://qr-reader.invalid/";

    private static final int CAMERA = 1, OPEN = 2, SAVE = 3;

    private FrameLayout frame;
    private WebView web;
    private PermissionRequest cameraRequest;
    private ValueCallback<Uri[]> filesRequest;
    private final Saver saver = new Saver();

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        // Reading takes a while, and nobody touches the screen meanwhile.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        frame = new FrameLayout(this);
        setContentView(frame);
        if (Build.VERSION.SDK_INT >= 30) {
            // Newer versions draw apps behind the bars at the top and bottom unless told otherwise.
            frame.setOnApplyWindowInsetsListener((view, insets) -> {
                Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                view.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return WindowInsets.CONSUMED;
            });
        }
        showPage();
    }

    private void showPage() {
        web = new WebView(this);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        web.setWebViewClient(new Client());
        web.setWebChromeClient(new Chrome());
        web.addJavascriptInterface(saver, "Saver");
        frame.addView(web);
        web.loadUrl(PAGE);
    }

    // Tells the page whether it can be seen. It turns the camera off while it cannot.
    @Override
    protected void onStop() {
        web.onPause();
        super.onStop();
    }

    @Override
    protected void onStart() {
        super.onStart();
        web.onResume();
    }

    @Override
    protected void onDestroy() {
        web.destroy();
        super.onDestroy();
    }

    private byte[] asset(String name) throws IOException {
        try (InputStream in = getAssets().open(name)) {
            ByteArrayOutputStream all = new ByteArrayOutputStream();
            byte[] part = new byte[65536];
            for (int n; (n = in.read(part)) > 0; ) all.write(part, 0, n);
            return all.toByteArray();
        }
    }

    private void say(String text) {
        Toast.makeText(this, text, Toast.LENGTH_LONG).show();
    }

    // ---- The page ----

    private final class Client extends WebViewClient {
        /** Answers every request of the page from inside the app. */
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
            try {
                if (request.getUrl().toString().equals(PAGE)) {
                    return new WebResourceResponse("text/html", "utf-8", new ByteArrayInputStream(asset("qr-reader.html")));
                }
            } catch (IOException e) {
                throw new IllegalStateException("The page is missing in the app", e);
            }
            return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Collections.<String, String>emptyMap(), new ByteArrayInputStream(new byte[0]));
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            return true; // there is nowhere else to go
        }

        @Override
        public void onPageFinished(WebView view, String url) {
            view.evaluateJavascript("!!document.querySelector('.qrr')", works -> {
                if (!"true".equals(works)) {
                    new AlertDialog.Builder(MainActivity.this)
                            .setMessage("The part of Android that shows pages is too old for this app. Please update \"Android System WebView\" and \"Chrome\" in the Play Store, then open the app again.")
                            .setPositiveButton(android.R.string.ok, null)
                            .show();
                }
            });
            try {
                view.evaluateJavascript(new String(asset("save.js"), "UTF-8"), null);
            } catch (IOException e) {
                throw new IllegalStateException("save.js is missing in the app", e);
            }
        }

        /** Android ended the page, usually for lack of memory. Everything it read is stored, so just show it again. */
        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            frame.removeView(view);
            view.destroy();
            showPage();
            return true;
        }
    }

    private final class Chrome extends WebChromeClient {
        /** The page wants to use the camera. */
        @Override
        public void onPermissionRequest(PermissionRequest request) {
            if (!Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                request.deny();
            } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                request.grant(new String[] {PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            } else {
                cameraRequest = request;
                requestPermissions(new String[] {Manifest.permission.CAMERA}, CAMERA);
            }
        }

        /** Somebody pressed "Open files". */
        @Override
        public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
            if (filesRequest != null) filesRequest.onReceiveValue(null);
            filesRequest = callback;
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("*/*")
                    .putExtra(Intent.EXTRA_MIME_TYPES, new String[] {"video/*", "image/*", "text/*"})
                    .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            return start(intent, OPEN);
        }
    }

    private boolean start(Intent intent, int code) {
        try {
            startActivityForResult(intent, code);
            return true;
        } catch (ActivityNotFoundException e) {
            say("This device has no app for choosing files.");
            onActivityResult(code, RESULT_CANCELED, null);
            return true;
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        if (code != CAMERA || cameraRequest == null) return;
        if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
            cameraRequest.grant(new String[] {PermissionRequest.RESOURCE_VIDEO_CAPTURE});
        } else {
            cameraRequest.deny();
        }
        cameraRequest = null;
    }

    @Override
    protected void onActivityResult(int code, int result, Intent data) {
        if (code == OPEN && filesRequest != null) {
            filesRequest.onReceiveValue(result == RESULT_OK && data != null ? chosen(data) : null);
            filesRequest = null;
        } else if (code == SAVE) {
            boolean ready = result == RESULT_OK && data != null && saver.open(data.getData());
            web.evaluateJavascript("SQ.placeChosen && SQ.placeChosen(" + ready + ")", null);
        }
    }

    private static Uri[] chosen(Intent data) {
        ClipData several = data.getClipData();
        if (several == null) return data.getData() == null ? null : new Uri[] {data.getData()};
        Uri[] files = new Uri[several.getItemCount()];
        for (int i = 0; i < files.length; i++) files[i] = several.getItemAt(i).getUri();
        return files;
    }

    // ---- Saving ----

    /** What save.js calls. Its methods run on another thread than the rest. */
    private final class Saver {
        private Uri place;
        private OutputStream out;

        @JavascriptInterface
        public void choosePlace(String name) {
            // With any other type than this one, some versions add an ending to the name.
            Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE)
                    .setType("application/octet-stream")
                    .putExtra(Intent.EXTRA_TITLE, name);
            runOnUiThread(() -> start(intent, SAVE));
        }

        synchronized boolean open(Uri chosen) {
            place = chosen;
            try {
                // "t" cuts off what is left of an older file. Without it, a longer one would keep its end.
                out = getContentResolver().openOutputStream(chosen, "wt");
                return out != null;
            } catch (IOException | RuntimeException e) {
                say("This place cannot be written to. Choose another one.");
                return false;
            }
        }

        @JavascriptInterface
        public synchronized boolean write(String piece) {
            try {
                out.write(Base64.decode(piece, Base64.DEFAULT));
                return true;
            } catch (IOException | RuntimeException e) {
                return false;
            }
        }

        /** Ends the file, or removes it if something went wrong. */
        @JavascriptInterface
        public synchronized boolean finish(boolean fine) {
            try {
                out.close();
            } catch (IOException | RuntimeException e) {
                fine = false;
            }
            out = null;
            if (!fine) {
                try {
                    DocumentsContract.deleteDocument(getContentResolver(), place);
                } catch (IOException | RuntimeException e) {
                    // Then a part of it stays behind.
                }
            }
            String text = fine ? "Saved" : "The file could not be saved. Is there enough room?";
            runOnUiThread(() -> say(text));
            return fine;
        }
    }
}
