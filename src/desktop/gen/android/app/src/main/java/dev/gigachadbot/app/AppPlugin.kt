// What the app needs from Android itself: a restart, and its own updates. Called by src/android.rs only.
//
// - An update is a session of Android's PackageInstaller: Android refuses an APK signed with another key or of an older version
// - Installing ends the app. Where Android lets the app update itself unasked (Android 12+, "Install unknown apps" allowed) the
//   update therefore waits until the app has been away for AWAY_MS: a file chooser or a glance at another app must not end it
// - Everywhere else Android has to ask, so the session is committed at once, while the app may still show the question
package dev.gigachadbot.app

import android.app.Activity
import android.app.AlarmManager
import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInstaller
import android.content.pm.PackageInstaller.SessionParams
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.webkit.WebView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.IntentCompat
import androidx.core.content.pm.PackageInfoCompat
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread
import org.json.JSONObject

private const val TAG = "GigaChadUpdate"
private const val AWAY_MS = 60_000L
private const val TIMEOUT_MS = 30_000
private const val EXTRA_SESSION = "session"

@InvokeArg
class UpdateArgs {
    lateinit var manifestUrl: String
}

@TauriPlugin
class AppPlugin(private val activity: Activity) : Plugin(activity) {
    @Command
    fun restart(invoke: Invoke) {
        invoke.resolve()
        val launch = activity.packageManager.getLaunchIntentForPackage(activity.packageName)!!
        activity.startActivity(Intent.makeRestartActivityTask(launch.component))
        Runtime.getRuntime().exit(0)
    }

    /** Resolves with `version` when the manifest names a newer build than the installed one. */
    @Command
    fun checkUpdate(invoke: Invoke) = inBackground(invoke) { manifestUrl ->
        val manifest = readManifest(manifestUrl)
        JSObject().apply { if (isNewer(manifest)) put("version", manifest.getString("version")) }
    }

    /** Downloads the update into an install session; resolves once Android has the whole APK. */
    @Command
    fun installUpdate(invoke: Invoke) = inBackground(invoke) { manifestUrl ->
        val manifest = readManifest(manifestUrl)
        if (isNewer(manifest)) {
            val session = download(URL(manifest.getString("url")))
            if (mayInstallUnasked()) UpdateInstaller.commitOnceAway(activity, session) else UpdateInstaller.commit(activity, session)
        }
        JSObject()
    }

    override fun load(webView: WebView) {
        UpdateInstaller.dropLeftovers(activity)
        // The plugin may load after the activity's first onResume
        UpdateInstaller.onShown(activity)
    }

    override fun onResume(activity: AppCompatActivity) = UpdateInstaller.onShown(activity)

    override fun onStop(activity: AppCompatActivity) = UpdateInstaller.onLeft(activity)

    private fun inBackground(invoke: Invoke, answer: (manifestUrl: String) -> JSObject) {
        val manifestUrl = invoke.parseArgs(UpdateArgs::class.java).manifestUrl
        thread {
            try {
                invoke.resolve(answer(manifestUrl))
            } catch (error: Exception) {
                Log.w(TAG, "update failed", error)
                invoke.reject(error.message ?: error.toString())
            }
        }
    }

    private fun isNewer(manifest: JSONObject): Boolean {
        val installed = activity.packageManager.getPackageInfo(activity.packageName, 0)
        return manifest.getLong("versionCode") > PackageInfoCompat.getLongVersionCode(installed)
    }

    private fun mayInstallUnasked() =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && activity.packageManager.canRequestPackageInstalls()

    private fun open(url: URL): HttpURLConnection {
        val connection = url.openConnection() as HttpURLConnection
        connection.connectTimeout = TIMEOUT_MS
        connection.readTimeout = TIMEOUT_MS
        if (connection.responseCode != HttpURLConnection.HTTP_OK) throw IOException("$url answered ${connection.responseCode}")
        return connection
    }

    private fun readManifest(url: String) = JSONObject(open(URL(url)).inputStream.bufferedReader().use { it.readText() })

    /** The id of a new install session that holds the APK at `url`. */
    private fun download(url: URL): Int {
        val installer = activity.packageManager.packageInstaller
        // Downloads that never got installed
        UpdateInstaller.abandonSessions(activity)
        val params = SessionParams(SessionParams.MODE_FULL_INSTALL)
        params.setAppPackageName(activity.packageName)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) params.setRequireUserAction(SessionParams.USER_ACTION_NOT_REQUIRED)
        val id = installer.createSession(params)
        try {
            installer.openSession(id).use { session ->
                val connection = open(url)
                val size = connection.contentLengthLong
                connection.inputStream.use { apk ->
                    session.openWrite("app.apk", 0, size).use { out ->
                        val copied = apk.copyTo(out)
                        if (size >= 0 && copied != size) throw IOException("got $copied of $size bytes from $url")
                        session.fsync(out)
                    }
                }
            }
        } catch (error: Exception) {
            installer.abandonSession(id)
            throw error
        }
        return id
    }
}

/** Commits a downloaded session, at once or by an alarm (which also reaches a frozen or ended app), and shows Android's question if it has one. */
class UpdateInstaller : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, NO_STATUS)
        when (status) {
            NO_STATUS -> commit(context, intent.getIntExtra(EXTRA_SESSION, 0))
            PackageInstaller.STATUS_PENDING_USER_ACTION -> {
                val question = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_INTENT, Intent::class.java) ?: return
                context.startActivity(question.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            }
            PackageInstaller.STATUS_SUCCESS -> Unit
            else -> Log.w(TAG, "install failed ($status): ${intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE)}")
        }
    }

    companion object {
        private const val NO_STATUS = Int.MIN_VALUE

        // Guarded by this object's lock: the download ends on its own thread while the user leaves or returns
        /** The session that waits for the app to be left. */
        private var pendingSession: Int? = null

        /** The activity the user sees, null while the app is away. */
        private var shown: Activity? = null
        private var hasDroppedLeftovers = false

        /** Once per process: an alarm an ended process left behind then finds no session to install while the app is in use. */
        @Synchronized
        fun dropLeftovers(context: Context) {
            if (!hasDroppedLeftovers) abandonSessions(context)
            hasDroppedLeftovers = true
        }

        fun abandonSessions(context: Context) {
            val installer = context.packageManager.packageInstaller
            for (session in installer.mySessions) {
                try {
                    installer.abandonSession(session.sessionId)
                } catch (error: SecurityException) {
                    Log.w(TAG, "session ${session.sessionId} is already gone", error)
                }
            }
        }

        /** Install the downloaded `session` once the app has been away for AWAY_MS; it may have been left during the download. */
        @Synchronized
        fun commitOnceAway(context: Context, session: Int) {
            pendingSession = session
            if (shown == null) commitLater(context, session)
        }

        @Synchronized
        fun onShown(activity: Activity) {
            shown = activity
            pendingSession?.let { cancelCommit(activity, it) }
        }

        /** An older activity may stop only after its successor is shown: the app is not away then. */
        @Synchronized
        fun onLeft(activity: Activity) {
            if (shown !== activity) return
            shown = null
            pendingSession?.let { commitLater(activity, it) }
        }

        private fun intent(context: Context, session: Int, mutability: Int): PendingIntent {
            val target = Intent(context, UpdateInstaller::class.java).putExtra(EXTRA_SESSION, session)
            return PendingIntent.getBroadcast(context, mutability, target, PendingIntent.FLAG_UPDATE_CURRENT or mutability)
        }

        fun commit(context: Context, session: Int) {
            // Mutable: Android adds the result
            val mutable = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) PendingIntent.FLAG_MUTABLE else 0
            try {
                context.packageManager.packageInstaller.openSession(session).use { it.commit(intent(context, session, mutable).intentSender) }
            } catch (error: Exception) {
                Log.w(TAG, "install of session $session failed", error)
            }
        }

        private fun alarm(context: Context, session: Int) = intent(context, session, PendingIntent.FLAG_IMMUTABLE)

        private fun commitLater(context: Context, session: Int) {
            val at = SystemClock.elapsedRealtime() + AWAY_MS
            context.getSystemService(AlarmManager::class.java)
                .setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, at, alarm(context, session))
        }

        private fun cancelCommit(context: Context, session: Int) {
            context.getSystemService(AlarmManager::class.java).cancel(alarm(context, session))
        }
    }
}
