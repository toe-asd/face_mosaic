# Automatic Face Mosaic Generator（自動人臉馬賽克產生器）

使用 **Python + OpenCV + NumPy** 開發的隱私保護工具，提供兩項功能：

| 功能 | 說明 | 可以還原嗎？ |
|---|---|---|
| 🙈 **Face Mosaic**（一般馬賽克） | 自動偵測圖片中的**人臉**並套用馬賽克，也可以**手動指定**其他敏感區域（車牌、文件、名牌…）。只有被指定的區域會被處理，其餘部分維持原圖內容。 | ❌ 不可還原 |
| 🔐 **Encrypted Mosaic**（加解密馬賽克） | 一樣把臉打上馬賽克，但原本的臉會以 **AES-256-GCM** 加密後藏進圖片（LSB 隱寫）。外觀和一般馬賽克相同，**知道密碼的人**可以把臉還原。 | ✅ 用密碼還原 |

兩項功能都提供兩種使用方式：

- **網頁介面**（Streamlit）：上傳圖片、調整參數、並排比較、下載結果，適合一般使用。
- **命令列**（CLI）：一行指令處理圖片，適合批次處理。

![網頁介面：人臉馬賽克](docs/screenshot_ui.png)

---

## 目錄

1. [系統需求](#一系統需求)
2. [安裝步驟](#二安裝步驟)
3. [啟動程式](#三啟動程式)
4. [使用流程](#四使用流程)
5. [介面功能說明（人臉馬賽克）](#五介面功能說明人臉馬賽克)
6. [加密與還原](#六加密與還原)
7. [命令列使用方式](#七命令列使用方式)
8. [常見問題](#八常見問題)
9. [專案結構與程式架構](#九專案結構與程式架構)
10. [隱私保護說明](#十隱私保護說明)
11. [已知限制](#十一已知限制)

---

## 一、系統需求

| 項目 | 需求 |
|---|---|
| 作業系統 | Windows 10/11、macOS、Linux |
| Python | **3.9 ～ 3.13**（建議 3.10 或 3.11）。太新的版本（例如 3.15）部分套件可能尚未支援 |
| 主要套件 | `opencv-python`（**4.x 版**）、`numpy`、`streamlit`、`cryptography`（加密與還原功能） |
| 瀏覽器 | Chrome、Edge、Firefox 等任一現代瀏覽器 |

> ⚠️ **OpenCV 必須是 4.x 版。** OpenCV 5 移除了本專案用來偵測人臉的 `cv2.CascadeClassifier` 與內建的
> Haar 模型。`requirements.txt` 已限制版本為 `>=4.8,<5`，照下方步驟安裝即可。

---

## 二、安裝步驟

以下以 **Windows** 為例（命令提示字元 cmd 或 PowerShell 皆可，差異寫在步驟 4）；macOS／Linux 的差異寫在各步驟中。

### 步驟 1：進入專案資料夾

把專案解壓縮後，在資料夾中開啟 PowerShell（或用 `cd` 切換過去）：

```bash
cd C:\Users\你的帳號\Desktop\face_mosaic
```

### 步驟 2：確認已安裝的 Python 版本

```bash
py -0
```

會列出電腦上所有 Python 版本，例如：

```
 -V:3.15 *        Python 3.15 (64-bit)
 -V:3.10          Python 3.10 (64-bit)
```

請從中挑一個 **3.9 ～ 3.13** 的版本使用（以下以 3.10 為例）。
如果沒有合適的版本，可以執行 `winget install Python.Python.3.11`，或到
[python.org](https://www.python.org/downloads/windows/) 下載安裝（安裝時勾選 **Add python.exe to PATH**），
裝好後**重新開啟 PowerShell**。

> macOS／Linux：用 `python3 --version` 確認版本。

### 步驟 3：建立虛擬環境

虛擬環境可以讓本專案的套件與電腦上其他專案分開，避免版本衝突。

```bash
py -3.10 -m venv .venv
```

> macOS／Linux：`python3 -m venv .venv`

### 步驟 4：啟用虛擬環境

依你使用的終端機選擇對應指令。**怎麼分辨：** 提示字元開頭有 `PS`（例如 `PS C:\...>`）是 PowerShell；
只有 `C:\...>` 是命令提示字元 (cmd)。

| 終端機 | 指令 |
|---|---|
| **命令提示字元 (cmd)** | `.venv\Scripts\activate.bat` |
| **PowerShell** | `.venv\Scripts\Activate.ps1` |
| macOS／Linux | `source .venv/bin/activate` |

成功後，命令列最前面會出現 `(.venv)`。

> - 在 cmd 執行 `.ps1`，或在 PowerShell 執行 `.bat`，都可能失敗或沒有效果，請對照上表使用正確的指令。
> - PowerShell 出現「**因為這個系統上已停用指令碼執行**」時，先執行下面這行，再重新啟用一次：
>   ```bash
>   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
>   ```

### 步驟 5：更新 pip 並安裝套件

```bash
python -m pip install --upgrade pip
```

```bash
python -m pip install -r requirements.txt
```

> 💡 使用 `python -m pip` 而不是 `pip`，可以確保套件裝進目前啟用的 `.venv`。

### 步驟 6：確認安裝成功

```bash
python -c "import cv2, numpy, streamlit, cryptography; print('OpenCV', cv2.__version__)"
```

顯示 `OpenCV 4.x.x` 即代表安裝完成。也可以執行單元測試確認功能正常：

```bash
python -m pytest -q
```

顯示 `33 passed, 1 skipped` 即代表正常（略過的那一項需要真人照片，見[第九節](#九專案結構與程式架構)的「測試」）。

> 💡 之後每次重新開啟 PowerShell 使用本程式，只需要做**步驟 1 與步驟 4**（進入資料夾、啟用虛擬環境），
> 不需要重新安裝。

---

## 三、啟動程式

在已啟用虛擬環境 `(.venv)` 的狀態下執行：

```bash
python -m streamlit run app.py
```

（也可以直接打 `streamlit run app.py`；用 `python -m` 可以確保使用的是 `.venv` 裡的 Streamlit。）

瀏覽器會自動開啟 <http://localhost:8501>。如果沒有自動開啟，請手動在瀏覽器輸入這個網址。

- 第一次執行時 Streamlit 可能會詢問 Email，直接按 **Enter** 略過即可。
- 要關閉程式，回到 PowerShell 按 **Ctrl + C**。
- 網頁為英文介面，左側導覽有兩個頁面：**🙈 Face Mosaic**（一般馬賽克，見第四、五節）與 **🔐 Encrypted Mosaic**（加解密馬賽克，見第六節）。

---

## 四、使用流程

以下是 **🙈 Face Mosaic**（一般馬賽克）頁面的使用流程；加解密馬賽克請見[第六節](#六加密與還原)。

```
① 上傳圖片 → ② 設定參數 → ③（選用）加入手動區域 → ④ Detect and apply mosaic
   → ⑤ 檢查結果、排除誤判 → ⑥ 下載 → ⑦ Reset，處理下一張
```

1. **上傳圖片**：點選「Browse files」或把圖片拖曳到上傳區。支援 JPG、JPEG、PNG。
   上傳後會顯示檔名與尺寸（File／Size）。
2. **設定參數**：在左側側邊欄選擇遮蔽模式、調整 Block size（說明見下一節）。不確定時使用預設值即可。
3. **（選用）加入手動區域**：如果圖片中有車牌、證件、名牌等需要遮蔽的內容，
   展開「✏️ Manual regions … and exclusions」輸入位置並加入。
4. **按「✨ Detect and apply mosaic」**：系統會自動偵測人臉，連同手動區域一起處理，
   並左右並排顯示原圖（Original）與結果（Result）。
5. **檢查結果**：
   - 對照左側原圖上的框線，**確認每一張臉、每一個敏感資訊都有被框到**。
   - 有漏掉的 → 用手動區域補上；有被誤判成人臉的 → 在「Exclude false detections」中選擇其編號。
   - 修改後再按一次「✨ Detect and apply mosaic」更新結果。
6. **下載**：選擇 PNG 或 JPG，按「⬇️ Download PNG／JPG」儲存處理後的圖片。
7. **重設**：按側邊欄的「🔄 Reset」清除所有內容，重新上傳下一張圖片。

---

## 五、介面功能說明（人臉馬賽克）

介面分為**左側側邊欄**（⚙️ Settings）與**右側主畫面**（上傳、預覽、結果、下載）。

### 5.1 側邊欄：⚙️ Settings

#### Masking mode（遮蔽模式）

| 選項 | 效果 | 適用情境 |
|---|---|---|
| **Secure mosaic (recommended)**（加強馬賽克，預設） | 依區域大小自動放大方塊（長邊最多 6 格）、每個方塊加入隨機雜訊、網格隨機位移 | 一般公開分享，降低被 AI 辨識的風險 |
| **Standard mosaic**（標準馬賽克） | 固定大小的方塊，每塊填入平均顏色 | 只需要視覺上遮蔽 |
| **Solid fill (safest)**（純色遮蔽） | 整個區域塗滿黑色 | 高風險情境，完全不保留任何資訊 |

加強模式每次處理都有隨機性，結果會略有不同，這是正常的設計。

#### Block size（馬賽克方塊大小）

- 範圍 2 ～ 100 像素，預設 15。數值越大越模糊，越小保留越多細節。
- 在加強模式下，這是方塊的**最小值**；遇到大的臉，系統會自動使用更大的方塊。

#### Detect profile faces（偵測側臉）

預設開啟。除了正臉，也偵測朝向左右兩側的側臉。

#### Advanced（進階，預設收合）

| 設定 | 說明 |
|---|---|
| **Expand face box (%)** | 0 ～ 50%，預設 10%。人臉偵測框通常只包含五官，適度擴大可以一併遮住額頭、下巴與耳朵。 |
| **Detection strictness** | 即 minNeighbors，1 ～ 15，預設 5。**調低**比較容易偵測到人臉，但可能誤判；**調高**比較嚴格，但可能漏掉人臉。 |

#### 🔄 Reset

清除上傳的圖片、處理結果、手動區域與排除設定，回到初始狀態。

### 5.2 主畫面

#### ① 上傳圖片

- 點選或拖曳上傳 JPG／JPEG／PNG 圖片，上傳後顯示檔名與尺寸，可作為輸入手動區域座標時的參考。
- 若檔案損毀或格式不支援，會顯示紅色錯誤訊息。

#### ② ✏️ Manual regions and exclusions（手動區域與排除誤判，展開式面板）

| 欄位 | 說明 |
|---|---|
| x | 區域左上角距離圖片**左邊**的像素數 |
| y | 區域左上角距離圖片**上邊**的像素數 |
| Width | 區域的寬（像素） |
| Height | 區域的高（像素） |

- 右側預覽圖有座標格線，並即時以**橘色框（new）**顯示目前輸入的位置。
- 按「**➕ Add region**」後，該區域會變成**紅色框（M1、M2…）**並列在下方；按 🗑️ 可刪除。
- **Exclude false detections**：執行過一次偵測後才會出現。對照原圖上綠框的編號（F1、F2…）選擇誤判的框，
  再按一次「✨ Detect and apply mosaic」，該區域就不會被打馬賽克。

#### ③ ✨ Detect and apply mosaic

依目前的所有設定執行「人臉偵測 → 套用遮蔽」。只調整遮蔽參數時會沿用之前的偵測結果，所以重新處理很快。

#### ④ Original／Result（左右並排）

- **Original**：🟩 綠色 F1、F2… 是自動偵測到的人臉，🟥 紅色 M1、M2… 是手動加入的區域。
- **Result**：最終會被下載的圖片。

#### ⑤ 結果訊息

| 訊息 | 意義 |
|---|---|
| ✅ Masked … face(s) | 處理成功，顯示人臉與手動區域的數量 |
| ⚠️ No faces found | 沒有任何需要遮蔽的區域；可調低 Detection strictness，或用手動區域框選 |
| ℹ️ Settings changed | 調整參數後還沒重新處理，請再按一次「✨ Detect and apply mosaic」 |

#### ⑥ 下載

- 選擇 **PNG**（無損，檔案較大）或 **JPG**（檔案較小），按「⬇️ Download」，檔名為「原檔名_mosaic.png／jpg」。
- 下載的圖片**不包含**原圖的 EXIF 資料（例如 GPS 位置、拍攝裝置）。

---

## 六、加密與還原

一般馬賽克會把臉的資訊直接丟掉，無法還原。這個功能做的是「**可以用密碼還原的馬賽克**」：
圖片看起來和一般馬賽克一樣，但原本的臉已經加密後藏在圖片裡，只有知道密碼的人能把臉還原。

![網頁介面：加密與還原](docs/screenshot_crypt.png)

### 6.1 運作原理

```
加密：
  原圖 → 偵測人臉 ─┬─→ 擷取原臉 → 壓縮（JPEG 90 或 PNG 無損）→ AES-256-GCM 加密 ─┐
                   └─→ 臉部打馬賽克 ───────────────────────────────────────────────┴→ LSB 藏入 → PNG

還原：
  PNG → 讀出 LSB → 用密碼推導金鑰 → AES-GCM 驗證並解密（失敗就停止）→ 解壓縮 → 原臉貼回
```

| 步驟 | 技術 | 說明 |
|---|---|---|
| 金鑰推導 | **PBKDF2-HMAC-SHA256** | 200,000 次迭代、每次隨機的 16 bytes salt，從密碼推導 256-bit 金鑰，增加暴力猜密碼的成本 |
| 加密 | **AES-256-GCM** | 每次隨機的 12 bytes nonce；密文後附 16 bytes 驗證標籤，密碼錯誤或資料被改都會驗證失敗 |
| 防竄改 | GCM 的 AAD（附加驗證資料） | 人臉座標、salt、nonce 等表頭不加密，但一起驗證；被修改也會驗證失敗 |
| 藏入圖片 | **LSB 隱寫** | 把資料寫進每個像素 R、G、B 的最低 1 位元（不夠時用 2 位元），肉眼看不出差異（PSNR 約 58 dB） |

藏入資料的格式（`face_crypt/container.py`）：

```
FENC（4）| 版本 = 3（1）| 人臉數 n（1）| n × [x, y, w, h（各 2）+ 長度（4）]
| salt（16）| nonce（12）| 密文長度（4）| 密文 + GCM 驗證標籤（16）
```

### 6.2 網頁使用方式

在網頁左側點選 **🔐 Encrypted Mosaic**（加解密馬賽克）。

**🔒 Encrypt 分頁**

1. 上傳圖片（JPG／PNG），在 **Password** 與 **Confirm password** 輸入兩次密碼（建議 8 個字元以上）。
2. 選項：

   | 選項 | 說明 |
   |---|---|
   | **Detect profile faces** | 預設開啟，同時偵測側臉。 |
   | **Advanced → Lossless (store faces as PNG)** | 預設關閉：原臉以 JPEG 品質 90 保存，還原後與原圖有些微差異（PSNR 約 34 dB 以上，肉眼很難分辨）。勾選後可完全還原，但資料較大，小圖可能容量不足。 |
   | **Advanced → Automatic block size** | 預設開啟：每張臉使用 max(16, 臉寬 ÷ 10) 像素的方塊；取消勾選時改用下方的 Block size。 |

3. 按「🔒 Encrypt」，畫面並排顯示 Original（標出人臉）與 Encrypted mosaic，並列出
   Faces（人臉數）、Hidden data（藏入資料量與佔容量比例）、PSNR vs. plain mosaic（與純馬賽克圖的 PSNR）。
4. 按「⬇️ Download encrypted PNG」，檔名為「原檔名_encrypted.png」。

報告用的比較圖（`comparison.png`、`cipher_analysis.png`）請用命令列 `crypt_cli.py` 產生，見 7.2 節。

**🔓 Decrypt 分頁**

1. 上傳加密後的 PNG，在 **Password** 輸入密碼。
2. 按「🔓 Decrypt」，並排顯示 Encrypted 與 Restored。
3. 按「⬇️ Download restored PNG」，檔名為「原檔名_restored.png」。

### 6.3 錯誤訊息

| 網頁訊息 | 原因與處理 |
|---|---|
| Verification failed: wrong password, or the image was modified | 確認密碼（含大小寫、空白）。密碼正確仍失敗，代表圖片被改過。不會產生任何結果。 |
| No hidden data found | 不是本工具加密的圖，或已被轉檔、縮放、截圖、重新壓縮。 |
| Could not decrypt … older, unsupported format | 資料損毀，或是改用 AES-256-GCM 之前（混沌加密）的舊格式，請用原圖重新加密。 |
| No faces found | 換一張正臉較清楚的照片。 |
| The image is too small to hold the encrypted faces | 圖片容量不足；請改用較大的圖，或取消 Lossless。 |

### 6.4 使用時請注意

- **只能用 PNG 原檔傳遞。** 資料藏在像素的最低位元，轉成 JPG、縮放、截圖，或上傳到 LINE、Messenger、IG、FB
  等會重新壓縮的平台後，就無法還原。要傳給別人時，請用 Google Drive、Email 附件或隨身碟傳送原檔。
- **忘記密碼就無法還原**，工具沒有任何備份或重設機制。
- 密碼請用其他管道交給需要還原的人，不要和圖片放在一起。
- 本工具只能還原**它自己加密的圖片**；一般的馬賽克圖（包括網路上的圖）沒有藏入任何資料，無法還原。

---

## 七、命令列使用方式

不開瀏覽器，直接用指令處理圖片（同樣需要先啟用虛擬環境）。

### 7.1 人臉馬賽克（`cli.py`）

```bash
python cli.py photo.jpg
```

結果預設存為 `photo_mosaic.jpg`。指定輸出檔名、方塊大小與模式：

```bash
python cli.py photo.jpg -o result.png -b 20 -m solid
```

加入手動區域（可重複多次，格式為 `x,y,寬度,高度`）：

```bash
python cli.py photo.jpg --region 570,505,280,50 --region 40,40,120,60
```

| 參數 | 說明 | 預設 |
|---|---|---|
| `-o, --output` | 輸出路徑（.jpg / .png） | `<原檔名>_mosaic.<副檔名>` |
| `-m, --mode` | `secure` 加強馬賽克／`mosaic` 標準馬賽克／`solid` 純色遮蔽 | `secure` |
| `-b, --block-size` | 馬賽克方塊大小 | 15 |
| `--max-blocks` | secure 模式：區域長邊最多切成幾格 | 6 |
| `--noise` | secure 模式：隨機雜訊強度 | 12 |
| `-p, --padding` | 人臉框擴大比例（0.1 = 10%） | 0.1 |
| `-n, --min-neighbors` | 人臉偵測嚴格度 | 5 |
| `--no-profile` | 不偵測側臉 | — |
| `-r, --region X,Y,W,H` | 手動遮蔽區域，可重複指定 | — |

結束代碼：`0` 成功、`1` 發生錯誤、`2` 沒有任何需要遮蔽的區域（未輸出檔案）。

### 7.2 加密與還原（`crypt_cli.py`）

加密（輸出必須是 `.png`）：

```bash
python crypt_cli.py encrypt -i photo.jpg -o photo_encrypted.png
```

還原：

```bash
python crypt_cli.py decrypt -i photo_encrypted.png -o photo_restored.png
```

省略 `-p` 時，程式會以不顯示字元的方式詢問密碼，避免密碼留在指令紀錄裡。
加密時預設會在輸出資料夾另外產生 `comparison.png` 與 `cipher_analysis.png` 兩張報告用圖。

| 子指令 | 參數 | 說明 |
|---|---|---|
| `encrypt` | `-i, --input` | 輸入圖片（JPG／PNG） |
| | `-o, --output` | 輸出圖片（必須是 `.png`） |
| | `-p, --password` | 密碼（省略則互動輸入） |
| | `--lossless` | 原臉改用 PNG 無損保存（可完全還原，資料較大） |
| | `--block-size` | 馬賽克方塊大小（預設 max(16, 臉寬 ÷ 10)） |
| | `--no-profile` | 不偵測側臉 |
| | `--no-report` | 不輸出報告用圖 |
| `decrypt` | `-i, --input` | 加密後的 PNG |
| | `-o, --output` | 還原後的圖片（`.png`） |
| | `-p, --password` | 密碼（省略則互動輸入） |
| | `--original` | 原圖路徑（選用），印出每張臉的 PSNR |

結束代碼：`0` 成功、`1` 發生錯誤（例如密碼錯誤；此時不會輸出任何檔案）。

---

## 八、常見問題

| 問題 | 解決方式 |
|---|---|
| `No suitable Python runtime found` | 指定的 Python 版本沒有安裝。用 `py -0` 查看已安裝版本，改用其中 3.9～3.13 的版本。 |
| 啟用虛擬環境失敗、沒有出現 `(.venv)` | 確認終端機種類：cmd 用 `.venv\Scripts\activate.bat`，PowerShell 用 `.venv\Scripts\Activate.ps1`。 |
| `因為這個系統上已停用指令碼執行` | 執行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 後再啟用虛擬環境。 |
| `UnicodeDecodeError: 'cp950' codec can't decode...` | pip 版本過舊。執行 `python -m pip install --upgrade pip` 後再安裝。 |
| `module 'cv2' has no attribute 'CascadeClassifier'` 或「不含 Haar Cascade」 | 裝到 OpenCV 5。執行 `pip install "opencv-python>=4.8,<5"`。 |
| `ModuleNotFoundError: No module named 'cv2'`（或 streamlit） | 虛擬環境沒有啟用，或套件尚未安裝。確認命令列前有 `(.venv)`，再執行 `pip install -r requirements.txt`。 |
| `'streamlit' 不是內部或外部命令` | 同上，或改用 `python -m streamlit run app.py`。 |
| `ModuleNotFoundError: No module named 'cryptography'` | 執行 `python -m pip install -r requirements.txt`。若網頁仍出現此錯誤，先按 Ctrl + C 停止，再用 `python -m streamlit run app.py` 重新啟動（Streamlit 只在啟動時載入套件）。 |
| 不確定用的是哪個虛擬環境 | 執行 `python -c "import sys; print(sys.prefix)"`，應顯示本專案資料夾下的 `.venv`；不是的話先 `deactivate` 再重新啟用。 |
| pytest 出現 `import file mismatch` | 專案資料夾裡多了一份重複的專案（例如解壓縮時多一層 `face_mosaic\`）。刪除重複的資料夾與 `__pycache__` 後再執行。 |
| 沒有偵測到人臉 | 調低「人臉偵測嚴格度」、開啟「同時偵測側臉」，或用手動區域框選。 |
| 非人臉的地方被打上馬賽克 | 在「排除誤判的人臉」中選擇該編號，或調高「人臉偵測嚴格度」。 |
| 瀏覽器沒有自動開啟 | 手動前往 <http://localhost:8501>。 |

---

## 九、專案結構與程式架構

```
face_mosaic/
├── face_mosaic.py          # 核心模組：所有影像處理邏輯（不依賴任何介面）
├── app.py                  # Streamlit 網頁入口（頁面導覽）
├── ui/
│   ├── mosaic_page.py      # 網頁：🙈 Face Mosaic
│   └── crypt_page.py       # 網頁：🔐 Encrypted Mosaic
├── cli.py                  # 命令列介面：人臉馬賽克
├── crypt_cli.py            # 命令列介面：加密／還原
├── face_crypt/             # 加密與還原套件（AES-256-GCM + LSB 隱寫）
│   ├── aes.py              #   金鑰推導（PBKDF2）、AES-256-GCM 加解密
│   ├── container.py        #   藏入資料的打包格式
│   ├── stego.py            #   LSB 容量計算、嵌入、讀取
│   ├── pipeline.py         #   整合流程：偵測 → 馬賽克 → 加密 → 藏入／讀出 → 解密 → 還原
│   ├── report.py           #   報告用圖與 PSNR
│   └── errors.py           #   例外類別
├── requirements.txt        # 套件清單
├── docs/                   # 介面截圖（screenshot_ui.png、screenshot_crypt.png）
└── tests/
    ├── test_face_mosaic.py # 馬賽克功能的單元測試
    └── test_face_crypt.py  # 加密與還原的單元測試
```

採用**分層設計**：`ui/` 的網頁與 `cli.py`、`crypt_cli.py` 只負責與使用者互動，影像處理都呼叫 `face_mosaic.py`，加密與還原則呼叫 `face_crypt/`（它也重用 `face_mosaic.py` 的人臉偵測與馬賽克）。

### 核心函式（`face_mosaic.py`）

| 函式 | 功能 |
|---|---|
| `detect_faces(image)` | 使用 OpenCV Haar Cascade（正臉＋側臉）偵測人臉，回傳 Bounding Boxes `[(x, y, w, h), ...]` |
| `apply_mosaic(image, face_bbox, block_size)` | 將指定區域切成 Block，以 NumPy 計算每個 Block 的平均 RGB 並填滿，產生馬賽克 |
| `process_image(image, block_size)` | 整合偵測與遮蔽，處理圖片中所有人臉（以及手動區域），回傳 `ProcessResult` |
| `apply_solid_fill(image, bbox)` | 以純色覆蓋區域 |
| `secure_block_size(bbox, block_size, max_blocks)` | 依區域大小計算安全的方塊大小 |
| `load_image` / `load_image_from_bytes` | 讀取圖片並檢查格式（支援中文路徑） |
| `encode_image` / `save_image` | 將結果編碼為 JPG／PNG 或存檔 |

### 處理流程

```
讀取圖片（BGR）
  → detect_faces：灰階 → 直方圖等化 → Haar 正臉／側臉偵測 → 合併重疊框
  → 加入手動區域
  → 對每個區域：擷取區域 → BGR 轉 RGB → 切成 Block → 計算平均色 → 填滿 → 轉回 BGR 放回
  → 輸出結果（非指定區域的像素完全不變）
```

### 在其他程式中使用

```python
from face_mosaic import load_image, detect_faces, apply_mosaic, process_image, save_image

image = load_image("group.jpg")              # 讀取圖片（BGR ndarray）
faces = detect_faces(image)                  # [(x, y, w, h), ...]
one   = apply_mosaic(image, faces[0], 15)    # 只處理第一張臉
res   = process_image(image, block_size=15, mode="secure",
                      manual_regions=[(570, 505, 280, 50)])
print(res.face_count, res.faces, res.manual)
save_image(res.image, "group_mosaic.png")
```

### 加密與還原（`face_crypt/`）

| 函式 | 功能 |
|---|---|
| `protect_image(image, password, lossless=False)` | 偵測人臉、打馬賽克、加密原臉並以 LSB 藏入，回傳 `ProtectResult` |
| `restore_image(image, password)` | 讀出藏入的資料、驗證並解密，把原臉貼回，回傳 `RestoreResult` |
| `encrypt(input, output, password)` / `decrypt(input, output, password)` | 讀檔 → 處理 → 存成 PNG（驗證失敗時不輸出檔案） |
| `derive_key(password, salt)` | PBKDF2-HMAC-SHA256 推導 256-bit 金鑰 |
| `aes_gcm_encrypt` / `aes_gcm_decrypt` | AES-256-GCM 加解密；驗證失敗丟出 `AuthenticationError` |
| `embed_lsb` / `extract_lsb` / `lsb_capacity` | LSB 隱寫與容量計算 |

```python
from face_crypt import load_image, protect_image, restore_image, save_png

image = load_image("group.jpg")
res = protect_image(image, "my secret 2026")          # 加密
save_png("group_encrypted.png", res.image)
back = restore_image(load_image("group_encrypted.png"), "my secret 2026")  # 還原
save_png("group_restored.png", back.image)
```

### 測試

```bash
python -m pytest -q
```

正常結果為 `33 passed, 1 skipped`。被略過的是「用真人照片跑完整加密／還原」的測試，
設定環境變數 `FACE_CRYPT_TEST_IMAGE` 指向一張含正臉的照片後就會執行（cmd：`set FACE_CRYPT_TEST_IMAGE=C:\路徑\photo.jpg`）。

### 實作重點

- **BGR／RGB**：OpenCV 讀入的圖片為 BGR。計算平均色前先明確轉成 RGB，處理後再轉回 BGR，避免色彩通道混淆。
- **數值溢位**：以 `float64` 計算平均，避免 `uint8` 加總時溢位。
- **邊界處理**：區域寬高不是方塊大小的倍數時，邊緣較小的 Block 也會處理；超出圖片的框會自動裁切。
- **不修改原圖**：所有函式都回傳新圖片；指定區域以外的像素與原圖完全相同（有單元測試驗證）。
- **例外處理**：格式不支援 → `UnsupportedFormatError`；檔案損毀、空檔 → `ImageLoadError`；
  加密相關錯誤都繼承 `FaceCryptError`（`NoFaceError`、`CapacityError`、`NoHiddenDataError`、`AuthenticationError`）。
  介面會捕捉這些錯誤並顯示提示，不會直接當掉。
- **加密先於藏入**：原臉先壓縮再加密（加密後的資料無法壓縮），LSB 嵌入一定是最後一步，之後不能再改動像素。

---

## 十、隱私保護說明

### 馬賽克可以被「還原」嗎？

馬賽克會把一個方塊內的所有像素壓成一個平均色，**原始資訊已經遺失，無法真正還原**；
網路上的「去馬賽克」AI 只是憑空生成一張看似合理的臉。
真正的風險是**辨識**：深度學習模型可以把馬賽克臉和候選人照片比對，方塊越小（臉被切成越多格）越容易被認出。
因此本程式預設使用「加強馬賽克」，並提供「純色遮蔽」作為最安全的選項。

「🔐 加密與還原」產生的圖片則不同：原本的臉**仍然在圖片裡**，只是經過 AES-256-GCM 加密，
沒有密碼無法取出。它的安全性取決於密碼強度，請使用夠長、不容易猜到的密碼。

### 各類敏感資訊的處理方式

| 項目 | 處理方式 |
|---|---|
| 人臉 | 自動偵測（Haar Cascade 正臉＋側臉） |
| 車牌、證件、文件、名牌、螢幕、地址、QR Code／條碼 | 手動遮蔽區域 |
| 漏偵測的人臉 | 手動遮蔽區域 |
| 誤判為人臉的區域 | 排除誤判的人臉 |
| EXIF（GPS、拍攝裝置等） | 輸出時重新編碼，自動移除 |
| 需要日後還原的人臉 | 🔐 加密與還原（以密碼保護） |

### 使用時請注意

- **漏偵測是最常見的外洩原因**：沒被框到的區域不會被處理，下載前務必對照框線檢查。
- 高風險情境（例如證件、未成年人）請使用「純色遮蔽」。
- 不要把原始圖片和處理後的圖片一起分享。
- 還原後的圖片含有清楚的人臉，請和原圖一樣小心保管；`.gitignore` 已排除 `*_restored.png`、`*_encrypted.png`
  與報告用圖，避免不小心上傳到 GitHub。

---

## 十一、已知限制

- **人臉偵測**使用 Haar Cascade（傳統方法，速度快、不需額外模型），但對嚴重側臉、低頭、遮擋、
  很小或光線很暗的臉可能偵測不到；背景複雜時可能誤判。可用偵測嚴格度、手動區域與排除誤判功能補救。
  若需要更高準確率，可評估改用 OpenCV 的 DNN 偵測器（`cv2.FaceDetectorYN`／YuNet），只需替換
  `detect_faces()`，其他程式不用修改。
- **文字類敏感資訊**（身分證字號、電話、地址）目前無法自動偵測，需要 OCR 技術，請使用手動區域。
- OpenCV 內建的車牌模型是以俄羅斯車牌訓練，台灣車牌效果差，因此未採用；車牌請使用手動區域。
- **加密與還原**：
  - LSB 隱寫無法抵抗任何有損處理（JPG、縮放、截圖、社群平台重新壓縮），只能以 PNG 原檔傳遞。
  - 加密頁面目前只會自動偵測人臉，沒有手動區域與排除誤判功能。
  - 圖片越小、臉越多（或使用無損模式），越可能出現容量不足。
  - 舊版（混沌加密）產生的圖片與目前版本不相容。
