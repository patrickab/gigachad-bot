// Builds the APK around the Rust library; signs a release only when the environment holds the keystore.
import java.util.Base64
import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("rust")
}

val tauriProperties = Properties().apply {
    val propFile = file("tauri.properties")
    if (propFile.exists()) {
        propFile.inputStream().use { load(it) }
    }
}

val releaseKeystore = layout.buildDirectory.file("release.jks").get().asFile

android {
    compileSdk = 37
    namespace = "dev.gigachadbot.app"
    defaultConfig {
        manifestPlaceholders["usesCleartextTraffic"] = "false"
        applicationId = "dev.gigachadbot.app"
        minSdk = 26
        targetSdk = 37
        versionCode = tauriProperties.getProperty("tauri.android.versionCode", "1").toInt()
        versionName = tauriProperties.getProperty("tauri.android.versionName", "1.0")
    }
    // The release key, from the environment (.docs/desktop.md, "Signing key"). Without it the APK stays unsigned, and Android
    // installs no unsigned one.
    if (!System.getenv("ANDROID_KEYSTORE_BASE64").isNullOrEmpty()) {
        signingConfigs.create("release") {
            storeFile = releaseKeystore
            storePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
            keyAlias = "gigachad-bot"
            keyPassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")
        }
    }
    // The frontend lies uncompressed in the library: compress it in the APK, the download is what counts
    packaging.jniLibs.useLegacyPackaging = true
    buildTypes {
        getByName("debug") {
            manifestPlaceholders["usesCleartextTraffic"] = "true"
            isDebuggable = true
            isJniDebuggable = true
            isMinifyEnabled = false
            packaging {
                jniLibs.keepDebugSymbols.add("*/arm64-v8a/*.so")
                jniLibs.keepDebugSymbols.add("*/armeabi-v7a/*.so")
                jniLibs.keepDebugSymbols.add("*/x86/*.so")
                jniLibs.keepDebugSymbols.add("*/x86_64/*.so")
            }
        }
        getByName("release") {
            signingConfig = signingConfigs.findByName("release")
            optimization {
               enable = true
            }
            proguardFiles(
                *fileTree(".") {
                  include("**/*.pro")
                  exclude("build/**")
                }.files.toTypedArray()
            )
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }
    buildFeatures {
        buildConfig = true
    }
}

kotlin {
    compilerOptions {
        jvmTarget = JvmTarget.JVM_1_8
    }
}

rust {
    rootDirRel = "../../../"
}

dependencies {
    implementation("androidx.webkit:webkit:1.14.0")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.activity:activity-ktx:1.10.1")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-process:2.10.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.4")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.0")
}

apply(from = file("tauri.build.gradle.kts"))

// Signing needs the key as a file. A task writes it, as a build from the configuration cache does not run this script again
val writeReleaseKeystore by tasks.registering {
    val keystore = releaseKeystore
    doLast {
        keystore.delete()
        keystore.parentFile.mkdirs()
        keystore.createNewFile()
        keystore.setReadable(false, false)
        keystore.setReadable(true, true)
        keystore.writeBytes(Base64.getMimeDecoder().decode(System.getenv("ANDROID_KEYSTORE_BASE64")))
    }
}
tasks.matching { it.name.startsWith("validateSigning") && it.name.endsWith("Release") }.configureEach { dependsOn(writeReleaseKeystore) }
