package com.russoviller.cryogenic.ui.screens.content

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.*
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.*
import com.russoviller.cryogenic.game.account.AccountsManager
import com.russoviller.cryogenic.game.version.installed.Version
import com.russoviller.cryogenic.game.version.installed.VersionsManager
import com.russoviller.cryogenic.ui.base.BaseScreen
import com.russoviller.cryogenic.ui.guide.GuideKeys
import com.russoviller.cryogenic.ui.screens.NestedNavKey
import com.russoviller.cryogenic.ui.screens.NormalNavKey
import com.russoviller.cryogenic.viewmodel.ScreenBackStackViewModel
import kotlinx.coroutines.delay

@Composable
fun QxHome(
    backStackViewModel: ScreenBackStackViewModel,
    navigateToVersions: (Version) -> Unit,
    onLaunchGame: (Version?) -> Unit,
    onQuickPlayServer: (Version?, String) -> Unit,
    onOpenLink: (String) -> Unit,
    startGuideOnce: (GuideKeys.Keys) -> Unit,
    openFileManager: () -> Unit = {},
) {
    BaseScreen(screenKey = NormalNavKey.LauncherMain, currentKey = backStackViewModel.mainScreen.currentKey) { _ ->
        val version by VersionsManager.currentVersion.collectAsState()
        val account by AccountsManager.currentAccountFlow.collectAsState()
        val main = backStackViewModel.mainScreen
        fun settings(tab: NormalNavKey.Settings) {
            backStackViewModel.settingsScreen.clearWith(tab)
            main.removeAndNavigateTo(removes = backStackViewModel.clearBeforeNavKeys, screenKey = backStackViewModel.settingsScreen)
        }
        var more by remember { mutableStateOf(false) }
        CompositionLocalProvider(LocalContentColor provides MaterialTheme.colorScheme.onSurface) {
            Column(Modifier.fillMaxSize().padding(24.dp)) {
                Text("QUSIN X", letterSpacing = 6.sp)
                Text("Bản sửa đổi không chính thức, dựa trên Cryogenic Launcher của RussoViller", fontSize = 10.sp)
                Spacer(Modifier.weight(1f))
                Text(version?.getVersionName() ?: "Chọn phiên bản", fontSize = 34.sp, modifier = Modifier.clickable {
                    main.removeAndNavigateTo(remove = NestedNavKey.VersionSettings::class, screenKey = NormalNavKey.VersionsManager)
                })
                Text(account?.username ?: "Đăng nhập", modifier = Modifier.clickable {
                    main.navigateTo(screenKey = NormalNavKey.AccountManager(FirstLoginMenu.NONE))
                }.padding(vertical = 8.dp))
                Spacer(Modifier.weight(1f))
                if (more) Row(Modifier.horizontalScroll(rememberScrollState())) {
                    TextButton({ backStackViewModel.navigateToDownload(backStackViewModel.downloadModPackScreen) }) { Text("Modpack") }
                    TextButton({ backStackViewModel.navigateToDownload(backStackViewModel.downloadResourcePackScreen) }) { Text("Resource pack") }
                    TextButton({ backStackViewModel.navigateToDownload(backStackViewModel.downloadShadersScreen) }) { Text("Shader") }
                    TextButton({ main.navigateTo(screenKey = NormalNavKey.CryoMods) }) { Text("CryoMods") }
                    TextButton({ main.navigateTo(screenKey = NormalNavKey.Multiplayer) }) { Text("Chơi mạng") }
                    TextButton({ main.navigateTo(screenKey = NormalNavKey.TikTokLive) }) { Text("Live") }
                    TextButton({ settings(NormalNavKey.Settings.AboutInfo) }) { Text("Giới thiệu") }
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    TextButton({ backStackViewModel.navigateToDownload(backStackViewModel.downloadGameScreen) }) { Text("Tải game") }
                    TextButton({ backStackViewModel.navigateToDownload(backStackViewModel.downloadModScreen) }) { Text("Mod") }
                    TextButton({ settings(NormalNavKey.Settings.Control) }) { Text("Điều khiển") }
                    TextButton({ settings(NormalNavKey.Settings.Launcher) }) { Text("Cài đặt") }
                    TextButton({ more = !more }) { Text(if (more) "Ẩn" else "Thêm") }
                    Spacer(Modifier.weight(1f))
                    Button({ onLaunchGame(version) }, enabled = version != null) { Text("CHƠI", letterSpacing = 4.sp) }
                }
            }
        }
    }
}

@Composable
fun QxLaunch(version: Version, gameRendering: Boolean, visible: Boolean, onClose: () -> Unit, modifier: Modifier = Modifier) {
    val close by rememberUpdatedState(onClose)
    LaunchedEffect(gameRendering) { if (gameRendering) { delay(800L); close() } }
    LaunchedEffect(Unit) { delay(60000L); close() }
    if (visible) Box(modifier.fillMaxSize().background(Color(0xFF0E0E0E)).clickable { close() }, contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(version.getVersionName(), color = Color.White, fontSize = 20.sp)
            Spacer(Modifier.height(16.dp))
            LinearProgressIndicator(Modifier.width(160.dp), color = Color.White, trackColor = Color.DarkGray)
        }
    }
}

@Composable
fun QxBackdrop() {
    Box(Modifier.fillMaxSize().background(Color(0xFF0E0E0E)), contentAlignment = Alignment.BottomCenter) {
        Text("QUSIN X", color = Color.Gray, letterSpacing = 8.sp, modifier = Modifier.padding(16.dp))
    }
}

fun qxFlat(base: Modifier, shape: Shape, selected: Boolean, alpha: Float): Modifier =
    base.clip(shape).background(Color(if (selected) 0xFF2C2C2C else 0xFF161616).copy(alpha = alpha.coerceIn(0f, 1f)))
