### ライブラリ
- Pythonにはライブラリとよばれる「プログラムの集まり」が用意されている
- このライブラリを利用することで，様々な機能を持つプログラムを簡単に作成できるようになる

- 標準ライブラリ
  - Pythonをインストールした際に付属しているライブラリ
    - 例: ``math``（数学機能），``random``（乱数機能）

- 外部ライブラリ
  - Pythonの標準ライブラリに含まれておらず，必要に応じて追加でインストールするライブラリ
    - 例: Matplotlib（グラフ描画），PyTorch（深層学習），OpenCV（画像処理）

- ライブラリを使用する際は，必要なモジュールを読み込む（インポートする）
  - ``import モジュール名`` と記述する
  - モジュールに含まれる関数を使用する場合は，``モジュール名.関数名()`` と記述する

- サンプルプログラム
```python
# 累乗と平方根を求めるmathライブラリのpow()，sqrt()の使用例
import math # mathライブラリの導⼊
# math.pow(a, b) # aのb乗
print(math.pow(2, 5)) # 2の5乗
# math.sqrt(a) # ルートa
print(math.sqrt(2)) # 2の平⽅根（ルート2）
```
  - ``as`` を使用することで，インポートするモジュールに別名をつけることができる

- サンプルプログラム
```python
# mathライブラリにmという別名をつけた場合における
# 累乗と平方根を求めるpow()，sqrt()の使用例
import math as m   # mathライブラリをmとして導⼊
print(m.pow(2, 5)) # 2の5乗
print(m.sqrt(2))   # 2の平⽅根（ルート2）
```

###  opencvの画像読み込み
- OpenCVを使用するために，``cv2``モジュールをインポートする
- **``変数名 = cv2.imread(画像ファイル)``を使用する**
  - 画像ファイル名は文字列として指定する
  - 今回は画像ファイルをPythonプログラム実行時の作業フォルダに置いておく
  - 画像の読み込みに失敗した場合，変数には``None``が格納される

```python
import cv2
画像変数 = cv2.imread('画像ファイル名')
```

###  変数に読み込んだ画像の表示
- ``matplotlib``ライブラリを使用する
  - ``import matplotlib.pyplot as plt``でimportする
  - ``plt.imshow(変数名)``と``plt.show()``を使用する

```python
import matplotlib.pyplot as plt # ライブラリの導⼊
plt.imshow(画像変数)
plt.show()
```

- 入力画像を``soya.jpeg``とする
<img src="./soya.jpeg" width="50%">

- サンプルプログラム（ただし，正しい色で表示されない）
```python
import cv2
import matplotlib.pyplot as plt
# imageが画像変数
image = cv2.imread('soya.jpeg')
plt.imshow(image)
plt.show()
```

<img src="./soya-bgr.png" width="50%">

### OpenCVで画像を読み込む際の注意
- OpenCVでは，標準設定でカラー画像を読み込む際，**BGR（青・緑・赤）の順番で画素値を格納する**．一方，**MatplotlibではRGB（赤・緑・青）の順番で画素値を扱う**ため，正しい色で表示するには，**BGRからRGBに変換する必要がある**．
  - そこで，``cv2.cvtColor``を使用する
    - 画像の色空間の変換や色情報の並び順の変更を行う
  - ``cv2.COLOR_BGR2RGB``はBGRからRGBへの変換を指定する定数
    - 実装例: ``画像変数 = cv2.cvtColor(画像変数, cv2.COLOR_BGR2RGB)``

- サンプルプログラム
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('soya.jpeg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image)
plt.show()
```
<img src="./soya-rgb.png" width="50%">

### グレー画像の変換
- カラー画像からグレースケール画像に変更する際も，``cv2.cvtColor``を使用する
  - BGRからグレースケールに変換する``cv2.COLOR_BGR2GRAY``やRGBからグレースケールに変換する``cv2.COLOR_RGB2GRAY``を指定する
  - ただし，Matplotlibでは，グレースケール画像をそのまま表示すると，標準のカラーマップによって画素値に応じた色が付けられるため，グレースケール表示を指定する必要がある
    - ``plt.show()``の前に，``plt.gray()``を追加する

- サンプルプログラム（BGR → GRAYでグレー変換）
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('soya.jpeg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # BGR → グレー
plt.imshow(image)
plt.gray()
plt.show()
```
<img src="./soya-gray.png" width="50%">

- サンプルプログラム（BGR → RGB → GRAYでグレー変換）
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('soya.jpeg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR → RGB
image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) # RGB → グレー
plt.imshow(image)
plt.gray()
plt.show()
```
<img src="./soya-gray.png" width="50%">

### OpenCVによる画像の保存
- 変数に格納されている画像データをファイルに保存する
- ``cv2.imwrite(保存ファイル名, 変数名)``を使用する
- ファイル名は文字列とする
- 保存する画像のファイル形式は，ファイル名の拡張子によって決定される
- カラー画像を保存する場合，OpenCVでは基本的にBGRの順番で保存処理を行う

- サンプルプログラム
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('soya.jpeg')
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # BGR → グレー
cv2.imwrite('soya-result.jpeg', image) # ファイル書き出し
plt.imshow(image)
plt.gray()
plt.show()
```
- 以下の``soya-result.jpeg``が出力される
<img src="./soya-result.jpeg" width="50%">

- 代表的な画像フォーマットを扱うことができる
  - BMP形式（拡張子: ``bmp``）
  - JPEG形式（拡張子: ``jpeg`` または ``jpg``）
  - PNG形式（拡張子: ``png``）
  - PGM形式（拡張子: ``pgm``）
  - PPM形式（拡張子: ``ppm``）
  - TIFF（拡張子: ``tiff`` または ``tif``）

### PGM形式ファイルの読み込み
- 画像ファイル``test.pgm``（拡大図）
<img src="./pgm1.png" width="25%">

- ``test.pgm``の中身
  
```
P2
5 5
255
0   0   128 0   0
0   0   128 0   0
255 255 255 255 255
0   0   128 0   0
0   0   128 0   0

```

| 記述 | 意味 |
|---|---|
| `P2` | テキスト形式のグレースケール画像 |
| `5 5` | 幅5画素，高さ5画素 |
| `255` | 画素値の最大値 |
| 4行目以降 | 各画素の画素値 |

- サンプルプログラム
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('test.pgm')
image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # BGR → グレー
plt.imshow(image)
plt.gray()
plt.show()
```

- 出力結果
<img src="./output-pgm.png" width="50%">


### PPM形式ファイルの読み込み
- 画像ファイル``test.ppm``（拡大図）
<img src="./ppm1.png" width="25%">

- ``test.ppm``の中身

```
P3
2 2
255
255 0   0   0   255 0
0   0   255 0   0   0

```

| 記述 | 意味 |
|---|---|
| `P3` | テキスト形式のカラー画像 |
| `2 2` | 幅2画素，高さ2画素 |
| `255` | 各色成分の最大値 |
| 4行目以降 | 各画素のRGB値 |


| 位置 | RGB | 色 |
|---|---|---|
| 左上 | (255, 0, 0) | 赤 |
| 右上 | (0, 255, 0) | 緑 |
| 左下 | (0, 0, 255) | 青 |
| 右下 | (0, 0, 0) | 黒 |


- サンプルプログラム
```python
import cv2
import matplotlib.pyplot as plt
image = cv2.imread('test.ppm')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # BGR → RGB
plt.imshow(image)
plt.show()
```

- 出力結果
<img src="./output-ppm.png" width="50%">

