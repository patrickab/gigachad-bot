// The app's one screen: draws edge to edge and keeps the page above the keyboard.
package dev.gigachadbot.app

import android.graphics.Color
import android.os.Bundle
import android.view.View
import androidx.activity.SystemBarStyle
import androidx.activity.enableEdgeToEdge
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsCompat.Type

class MainActivity : TauriActivity() {
  override fun onCreate(savedInstanceState: Bundle?) {
    // Light icons whatever the system's theme: the app is dark by default
    val bars = SystemBarStyle.dark(Color.TRANSPARENT)
    enableEdgeToEdge(bars, bars)
    super.onCreate(savedInstanceState)
    keepPageAboveKeyboard(findViewById(android.R.id.content))
  }

  // An edge-to-edge window no longer shrinks for the keyboard. The page gets no bottom insets then, so newer webviews
  // do not make room for it a second time
  private fun keepPageAboveKeyboard(content: View) {
    ViewCompat.setOnApplyWindowInsetsListener(content) { view, insets ->
      val keyboard = insets.getInsets(Type.ime()).bottom
      view.setPadding(0, 0, 0, keyboard)
      if (keyboard == 0) return@setOnApplyWindowInsetsListener insets
      val bars = insets.getInsets(Type.systemBars())
      WindowInsetsCompat.Builder(insets)
        .setInsets(Type.ime(), Insets.NONE)
        .setInsets(Type.systemBars(), Insets.of(bars.left, bars.top, bars.right, 0))
        .build()
    }
  }
}
