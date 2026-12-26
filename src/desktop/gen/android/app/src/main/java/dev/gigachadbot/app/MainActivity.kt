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

  /**
   * Ends the page where the keyboard starts: an edge-to-edge window no longer shrinks for it, and the composer sits at the
   * bottom. The page then gets no bottom insets, so newer webviews do not make room for the keyboard a second time.
   */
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
