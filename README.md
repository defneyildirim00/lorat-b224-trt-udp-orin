# LoRAT B-224 (TensorRT) — Jetson Orin üzerinde canlı UDP takip hattı

Tek nesne takibi (SOT) için **LoRAT B-224** modelini **TensorRT FP16 motoruyla**,
üretimdeki gibi bir ffmpeg → UDP → tracker → UDP hattında çalıştırır. Kutuyu
fareyle seçersin, kutulu görüntü tekrar UDP'ye basılır; istersen başka bir
makineden izlersin.

Bu repo [`lorat-b224-udp-orin`](https://github.com/defneyildirim00/lorat-b224-udp-orin)
ile aynı hattı çalıştırır; tek farkı modelin torch yerine bu Orin'e derlenmiş bir
TensorRT motorunda koşması. **Bu Orin'de model 52 → 98 FPS (1.87x); uçtan uca
hatta kare başına 21 → 18 ms (~1.2x), kutular pratikte aynı**
([Ölçümler](#7-ölçümler)).

```
  video/kamera                 ORIN                          izleyici
  ────────────       ─────────────────────────       ──────────────────
   ffmpeg -re   ──►  udp://:1234  ──►  tracker  ──►  udp://:1235  ──►  ffplay/VLC
   (publish.sh)      (track.sh: kutuyu sen seçersin, kutulu     (view.sh)
                      görüntüyü geri yayınlar)
```

Üçü de ayrı süreç ve **ayrı makinede olabilir**. Hepsi tek Orin'de de çalışır;
değişen tek şey adresler ([Birden fazla makine](#5-birden-fazla-makine)).

---

## 1. Gereksinimler

| | |
|---|---|
| donanım | Jetson AGX Orin (JetPack 5.1 / L4T R35.x) |
| python | **3.8** — JetPack 5.1'in TensorRT bağlamaları sadece 3.8 için var |
| torch | NVIDIA'nın sistem paketi (CUDA'lı). `pip install torch` **yapma**, aarch64'te CUDA'sız sürüm gelir |
| tensorrt | JetPack'in sistem paketi + `trtexec` (`/usr/src/tensorrt/bin/trtexec`) |
| ffmpeg | libx264 encoder'ıyla: `sudo apt install ffmpeg` |
| disk | kurulum sırasında geçici ~2.5 GB, kalıcı ~880 MB (motor dahil) |

Kontrol:

```bash
python3.8 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python3.8 -c "import tensorrt; print(tensorrt.__version__)"
ls -l /usr/src/tensorrt/bin/trtexec
ffmpeg -encoders | grep libx264
```

## 2. Kurulum — üç ayrı adım

Üç adım **bilerek ayrı**. Biri ağırlık indirir, biri ffmpeg/port/video hazırlar,
biri motoru derler; birinin bozulması diğerini ilgilendirmez.

```bash
git clone https://github.com/defneyildirim00/lorat-b224-trt-udp-orin.git
cd lorat-b224-trt-udp-orin

./setup_model.sh      # ADIM 1: venv + bağımlılıklar + üstkaynak kod + ağırlıklar + duman testi
./setup_stream.sh     # ADIM 2: ffmpeg/port doğrulama + test videosu
./setup_engine.sh     # ADIM 3: TensorRT motoru + doğrulama
```

Motor **en sona** kalıyor çünkü doğrulama adımı `videos/` içindeki kareleri
kullanıyor: motorun torch ile aynı kutuları ürettiğini gerçek karelerde ölçüyor.

`setup_model.sh` ne yapıyor:

1. `python3.8`, sistem torch'u ve CUDA'yı doğrular
2. `venv/` oluşturur — **`--system-site-packages` ile**, çünkü torch/torchvision/
   tensorrt NVIDIA'dan sistem paketi olarak gelir ve venv içine kurulamaz
3. `requirements.txt`'i kurar (timm, safetensors, gdown)
4. `third_party/` altına üstkaynak kodu **sabit commit'te** klonlar:
   * [LoRAT](https://github.com/LitingLin/LoRAT) (ECCV 2024) — `5260744`
5. Ağırlıkları indirir:
   * DINOv2 ViT-B/14 sırt kemiği (torch hub önbelleğine)
   * LoRAT B-224 ağırlıkları (Google Drive klasörü; **~2 GB iner**, 52 MB'ı
     kullanılır, gerisi hemen silinir — tekil dosya linki yayınlanmamış, klasör
     de olduğu gibi inmek zorunda)
6. Duman testi: model kurulur, bir kare işlenir, süre yazdırılır

Tekrar çalıştırmak zararsız — var olanı atlar. Sadece doğrulamak için:
`./setup_model.sh --check` (hiçbir şey indirmez).

`setup_stream.sh` ne yapıyor: ffmpeg + libx264 var mı, UDP portları boş mu,
`net.core.rmem_max` yeterli mi, ve `videos/` boşsa test için hareketli hedefli
20 saniyelik bir klip üretir. Kendi videonu vermek için:
`./setup_stream.sh /yol/video.mp4`

`setup_engine.sh` ne yapıyor: bir sonraki bölüm.

## 3. TensorRT motoru

### Ne yapıyor

Torch modeli her karede Python'u baştan okur: hangi işlem sırada, veri ne
boyutta, hangi CUDA çekirdeği kullanılsın, ara sonuç belleğin neresine yazılsın.
Kararlar hep aynı çıkar ama her karede yeniden verilir.

TensorRT bu kararları **bir kez** verip bir dosyaya yazar. Üç adım:

```
weights/lorat/base.bin  +  DINOv2  +  third_party/LoRAT (kod)
        │
        │  torch.onnx.export            → hesap grafiği, statik şekiller
        ▼
   lorat_b224.onnx  (353 MB, fp32)
        │
        │  trtexec --fp16               → katman kaynaştırma, fp16, çekirdek seçimi
        ▼
   lorat_b224_fp16.engine  (177 MB)     ← ara ONNX silinir
```

Kazanç üç yerden geliyor: ardışık katmanlar tek çekirdekte birleşiyor (ara
sonuçlar belleğe hiç yazılmıyor), ağırlıklar fp16'ya inip yarı bant genişliği
kullanıyor, ve karar verme maliyeti tamamen kalkıyor.

**Ağırlıklar yeniden eğitilmiyor.** LoRA zaten resmi builder tarafından
(`optimize_for_inference=True`) ana ağırlıklara matematiksel olarak birleştirilir
— bu kayıpsız. Tek gerçek değişiklik fp32 → fp16 yuvarlaması, ve etkisi
doğrulama adımında ölçülüyor.

### Motor taşınmaz

`trtexec` derlerken her işlem için **bu çipte** hangi çekirdeğin en hızlı
olduğunu ölçüp dosyanın içine yazar. Başka bir cihazda — ya da aynı cihazda
JetPack/TensorRT sürümü değişince — o ölçüm geçersizdir:

```
[TRT] [W] Using an engine plan file across different models of devices is not
recommended and is likely to affect performance or even cause errors.
```

Bu uyarıyı görürsen motoru yeniden üret: `./setup_engine.sh --force`.

Bu yüzden motor repoda dağıtılmaz (`.gitignore`'da `*.engine`). Zaten 177 MB,
GitHub'ın dosya limitinin üstünde. Herkes kendi cihazında üretir — 1-2 dakika.

### Doğrulama neden zorunlu

fp16'ya inerken bazı ağırlıklar temsil edilemeyecek kadar küçük kalıyor;
`trtexec` bunu build sırasında zaten söylüyor:

```
117 weights are affected by this issue: Detected subnormal FP16 values.
```

Uyarı normaldir — **etkisi ölçülmelidir**. `setup_engine.sh` sonunda
`install/verify_engine.py` aynı karelerde iki yolu da koşturup kutuların ne kadar
örtüştüğüne bakar:

```
=== lorat_b224 | test_target.mp4 | 199 kare ===
  torch     :   52.4 FPS
  TensorRT  :   97.8 FPS
  hizlanma  :   1.87x
  uyum      : ortalama IoU 0.9810, en kotu 0.6895 (kare 157)
  ayrisma   : 2/199 kare < 0.8, en uzun art arda seri 1

  TAMAM: 2 tek karelik sicrama var, hepsi bir sonraki
  karede kapaniyor — belirsiz desenlerde beklenen davranis.
```

**Ölçüt tek karenin minimumu değil, art arda ayrışma serisi.** Sebebi:
skor haritasında birbirine çok yakın iki tepe varsa (tekrar eden desenler,
benzer komşu nesneler) fp16'nın binde birlik farkı argmax'ı öbür tepeye
kaydırabilir. `setup_stream.sh`'in ürettiği `test_target.mp4` tam olarak böyle —
hedef bir `testsrc2` deseni, kendini tekrar ediyor. Orada tek karelik ~30 piksel
sıçramalar görülür ve bir sonraki karede kapanır; takip bozulmaz. Gerçek bir
hedefte (UAV123 `car1`) en kötü kare 0.98'dir.

Bozuk bir motor böyle davranmaz: ayrışır ve **ayrık kalır**. Test bu yüzden
ortalama uyuma ve art arda ayrışma serisine bakar.

Kendi videonla doğrulamak için ilk karedeki hedefi ver:

```bash
./setup_stream.sh /yol/video.mp4
venv/bin/python install/verify_engine.py --bbox x,y,w,h --frames 400
```

### Torch'a dönmek

Motor ve torch aynı repoda yan yana durur; `track.sh` varsayılan olarak motoru
kullanır:

```bash
./track.sh                            # TensorRT motoru (varsayılan)
TRACKER_KEY=lorat_b224 ./track.sh     # torch — karşılaştırma için
```

Kodda değişen tek şey `src/lorat_infer.py` içindeki bir `if`: motor isteniyorsa
`trt_lorat.TRTLoRATModel` `self.model`'in yerine geçer. Kırpma, maske,
post-process, arama bölgesi — hepsi iki yolda da aynı torch kodu. Motor sadece
modelin ileri geçişini devralır.

Motor istenip dosya yoksa **sessizce torch'a düşmez**, hata verir — yoksa
"motor kullanıyorum" sanıp yanlış FPS ölçersin.

### Komutlar

```bash
./setup_engine.sh              # üret + doğrula
./setup_engine.sh --check      # sadece doğrula, üretme
./setup_engine.sh --force      # motor varsa bile baştan üret
./setup_engine.sh --keep-onnx  # 353 MB'lık ara dosyayı silme
```

## 4. Çalıştırma — üç terminal

**Hepsi tek makinede** — hiçbir adres yazmazsın, varsayılanlar `127.0.0.1`:

```bash
# TERMİNAL 1 — yayıncı (kamera rolü)
./publish.sh

# TERMİNAL 2 — tracker (kutuyu burada seçersin, kutular buraya yazılır)
./track.sh

# TERMİNAL 3 — izleyici
./view.sh
```

**İzleyici başka makinede** (Orin uçakta, operatör laptopta `192.168.1.50`):

```bash
# TERMİNAL 1 — ORIN'de. Tracker aynı makinede, adres gerekmez.
./publish.sh bike1.mp4

# TERMİNAL 2 — ORIN'de. İZLEYİCİNİN IP:PORT'U BURAYA YAZILIR.
VIEW=192.168.1.50:1235 ./track.sh

# TERMİNAL 3 — LAPTOPTA. Sadece kendi portu; IP yazılmaz.
./view.sh 1235
# repo laptopta kurulu değilse, aynı işi VLC de yapar:
vlc udp://@:1235
```

> İzleyicinin adresi terminal 3'te değil, **terminal 2'de** verilir — çünkü ona
> gönderen taraf tracker'dır. Gönderen karşıdakinin adresini yazar, alan sadece
> kendi portunu ([Portlar: iki atlama, dört ayar](#portlar-iki-atlama-dört-ayar)).

Sıra önemli: önce yayıncı, sonra tracker, en son izleyici. Tracker yayın
gelmeden açılırsa bekler, ölmez.

**Kapatırken** ters sırada: izleyici `q`, tracker `q`, yayıncı `Ctrl-C`.
Yayıncıyı unutursan port dolu kalır; `pkill -x ffmpeg`.

### publish.sh kullanmadan — kendi UDP yayının

`publish.sh` bir ffmpeg sarmalayıcısından ibaret, `track.sh` de porta ne gelirse
onu dinler (içeride `cv2.VideoCapture(url, CAP_FFMPEG)`, yani ffmpeg'in açabildiği her kaynak). Yayını kendin verebilirsin: dosyadan, kameradan, ya da
hiç dosya olmadan sentetik bir kaynaktan.

#### Kritik: başlık tekrarı olmadan tek kare bile göremezsin

Akla ilk gelen komut çalışmaz:

```bash
# BU ÇALIŞMAZ — tracker sıfır kare görür, hata da vermez
ffmpeg -re -i video.mp4 -c:v libx264 -f mpegts udp://127.0.0.1:1234
```

H.264'te görüntüyü çözmek için **SPS/PPS** başlıkları gerekir ve bunlar normalde
akışın yalnızca başında bir kez gönderilir. Tracker akışa sonradan katıldığında
(ki normal durum budur) o başlıkları kaçırır; paketler gelir, hiçbiri çözülemez.
Ekranda hata yoktur, sadece görüntü gelmez.

Üç bayrak bunu çözer:

```
-g 30                                   saniyede bir keyframe
-x264-params "...:repeat-headers=1"     her keyframe SPS/PPS taşısın
-mpegts_flags +resend_headers           PAT/PMT sık sık tekrarlansın
```

Ölçüldü: bu bayraklar olmadan 0 kare, eklendiğinde akış anında tutuyor.

#### Çalışan komut

```bash
# TERMİNAL 1
./track.sh

# TERMİNAL 2 — dosyadan
ffmpeg -nostdin -re -stream_loop -1 -i /yol/video.mp4 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  -g 30 -x264-params "keyint=30:min-keyint=30:scenecut=0:repeat-headers=1" \
  -flush_packets 1 -mpegts_flags +resend_headers \
  -f mpegts "udp://127.0.0.1:1234?pkt_size=1316"
```

Görüntü tracker penceresinde belirir; kutuyu fareyle çizersin.

#### Dosyasız kaynaklar

**Sentetik (kamera yokken denemek için)** — diskte hiçbir dosya olmadan canlı
akış üretir:

```bash
ffmpeg -nostdin -re -f lavfi -i "testsrc2=s=1280x720:r=30" \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  -g 30 -x264-params "keyint=30:min-keyint=30:scenecut=0:repeat-headers=1" \
  -flush_packets 1 -mpegts_flags +resend_headers \
  -f mpegts "udp://127.0.0.1:1234?pkt_size=1316"
```

Bu Orin'de ölçüldü: 513 kare kesintisiz işlendi, `step` 16-19 ms.

**USB kamera** — girdi dışında aynı; canlı kaynakta `-re` **kullanma**, kamera
zaten gerçek zamanlı akıtır:

```bash
ffmpeg -nostdin -f v4l2 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  -g 30 -x264-params "keyint=30:min-keyint=30:scenecut=0:repeat-headers=1" \
  -flush_packets 1 -mpegts_flags +resend_headers \
  -f mpegts "udp://127.0.0.1:1234?pkt_size=1316"
```

**IP kamera (RTSP)** — ffmpeg'e hiç gerek yok, tracker doğrudan bağlanır:

```bash
./track.sh --url rtsp://kamera-ip/stream
```

> `--url`, `track.sh`'in verdiği varsayılanı ezer. RTSP bu repoda elde kamera
> olmadığı için **test edilmedi**; mekanizma UDP ile aynı olduğundan çalışması
> beklenir.

**Yerel dosyayı doğrudan vermek işe yaramaz.** `--url /yol/video.mp4` açılır ama
tracker "en yeni kare kazanır" politikasıyla çalıştığı için dosyayı anında okuyup
neredeyse hepsini atar (ölçüldü: 1 kare, gecikme 3.8 sn). Dosya için `publish.sh`
ya da yukarıdaki `-re`'li komut.

#### Port ve adres

```bash
IN_PORT=5000 ./track.sh          # 5000'i dinle (ffmpeg'deki portu da değiştir)
BIND=127.0.0.1 ./track.sh        # sadece yerelden kabul et (varsayılan 0.0.0.0)
```

Yayıncı **başka makinedeyse** ffmpeg'in sonundaki adres Orin'in IP'si olur:

```bash
-f mpegts "udp://10.0.195.41:1234?pkt_size=1316"
```

Tracker varsayılan olarak `0.0.0.0` dinlediği için ek ayar gerekmez.

#### İşe yaramazsa

```bash
# porta paket geliyor mu
ffmpeg -i udp://0.0.0.0:1234 -t 5 -f null -
```

Kare sayısı yazıyorsa yayın sağlam, sorun tracker tarafında. `no publisher on
:1234 yet` görüyorsan yayın hiç ulaşmıyor. Paket geliyor ama görüntü yoksa —
neredeyse her zaman başlık bayrakları atlanmıştır.

#### track.sh'siz

`track.sh` de sarmalayıcı; doğrudan da çağırabilirsin:

```bash
venv/bin/python src/track_live.py --tracker lorat_b224_trt_fp16 \
  --url udp://0.0.0.0:1234 --print-box
```

### Terminal 1 — hangi video yayınlanıyor

Video **sadece burada** seçilir. Tracker ile izleyici videoyu hiç bilmez; onlar
UDP'den ne gelirse onu alır (uçakta bu bacak zaten kameradır).

| komut | ne yapar |
|---|---|
| `./publish.sh` | `videos/` içindeki **ilk** mp4 (alfabetik) |
| `./publish.sh test_target.mp4` | `videos/` içinden isimle seç |
| `./publish.sh /yol/kendi_video.mp4` | klasör dışından, tam yol |
| `./publish.sh video.mp4 10.0.0.7:1234` | tracker başka makinedeyse onun adresi |

`videos/` içinde birden fazla mp4 varsa argümansız hal alfabetik ilkini alır ve bu
istediğin olmayabilir — ismi açıkça yaz. Klasörü `./setup_stream.sh` doldurur:
argümansız çalıştırırsan test klibi üretir, `./setup_stream.sh /yol/video.mp4`
dersen kendi videonu kopyalar (bu durumda test klibi üretilmez).

Yayın varsayılan olarak **döngüdedir**, klip bitince başa sarar:

```bash
LOOP=0 ./publish.sh              # bir kez oynat, bitince dur
FPS=25 ./publish.sh video.mp4    # kare hızını değiştir (tracker da aynı FPS'i kullanır)
```


### Terminal 2 — hedefi seçmek

Model ~10-15 saniye yüklenir. **Yükleme bitene kadar bekle** — üstteki
`loading ...` yazısı kaybolup `no target - drag a box, or click its two corners`
çıkınca seç. Erken çizersen kutu saklanır ama 2 saniyeden eskiyse atılır (üstünde
çizildiği kare eskimiş olur, tracker garantili ıskalar).

| tuş | |
|---|---|
| sürükle | kutuyu çiz — takip başlar. Takip sırasında da çalışır, `r` gerekmez |
| tek tık + tek tık | köşe-köşe seçim. Sürükleme tutmuyorsa bunu kullan |
| `r` | hedefi bırak / yarım kalan seçimi iptal et |
| `f` | resmi dondur (küçük veya hızlı hedefe nişan alırken) |
| `q` / `ESC` | çık |

Fare tuşuna basılıyken resim durur, yani her zaman **duran bir görüntüye**
nişan alırsın ve kutu tam olarak o kareyle eşleşir.

### Terminale yazılanlar

```
[sel] box #1 sent to tracker (xywh) = [588, 220, 54, 131]
[sub] INIT #1 done, box (xywh) = [588, 220, 54, 131] — tracking from here
[box] #1      xywh=579,231,77,112  center=617,287  conf=0.57  step=24-26ms  lag=30-48ms
```

`sent` ile `INIT` sayıları ekranın altında da görünür (`sel: sent N / init M`) ve
uyuşmazsa kırmızı olur — kutunun tracker'a ulaşıp ulaşmadığını kesin ayırt eder.

Kutu yazımını seyreltmek: `./track.sh --print-box 10` (her 10. kare).

### İki gecikme, ve aynı şey değiller

* **step** — `track()` çağrısının o karede harcadığı süre. Modelin kendi maliyeti.
* **lag** — kutu hazır olduğunda karenin yaşı. Tracker eski kareyle meşgulken
  yeni karenin beklediği süreyi de içerir. **Operatörün gördüğü gecikme budur.**

Çıkışta ikisinin de medyan/p95'i, ısınma karesi ayrı satırda ve kaç karenin hiç
işlenemediği yazdırılır. İlk kare hariç tutulur: CUDA çekirdek seçimi ~1.5-2.5
saniye sürer ve bu ölçüm değildir — kurulumda sahte bir kutuyla önden ödenir, o
yüzden senin ilk kutun ilk kareden itibaren normal hızda takip edilir.

### Terminal 3 — izleyici (view.sh ya da VLC)

`./view.sh` `udp://0.0.0.0:1235` dinler. **Dinleyen taraf olduğu için hiçbir IP'ye
ihtiyacı yoktur**; sadece portu bilmesi yeter, o da tracker'ın gönderdiği portla
aynı olmak zorunda.

```bash
./view.sh          # 1235 (varsayılan)
./view.sh 1236     # başka port — tracker da 1236'ya göndermeli
```

Portu iki tarafta birden değiştirmek gerekir, tek tarafta değiştirmek sessizce
siyah ekran demektir:

```bash
VIEW=127.0.0.1:1236 ./track.sh   # TERMİNAL 2: nereye gönderiyor
./view.sh 1236                   # TERMİNAL 3: nereyi dinliyor
```

Repo'nun kurulu olmadığı bir makinede izlemek için `view.sh` şart değil:
`vlc udp://@:1235` ya da `ffplay udp://0.0.0.0:1235` aynı işi görür.

### Portlar: iki atlama, dört ayar

Hat iki UDP atlamasından oluşur. Her atlamada **gönderen taraf karşıdakinin
adresini yazar; alan taraf sadece kendi portunu yazar.**

```
  TERMİNAL 1              TERMİNAL 2               TERMİNAL 3
  publish.sh              track.sh                 view.sh
  (gönderir)         (alır  ->  gönderir)          (alır)

      │  ATLAMA 1             │   ATLAMA 2             │
      └──── video ───────────►│──── kutulu görüntü ───►│
         kime: :1234       dinler: 1234            dinler: 1235
                           kime:   :1235
```

Terminal 2 ortada olduğu için **iki** ayar taşır: dinlediği port ve yolladığı
adres. Terminal 1 ile terminal 3'ün birer tane.

| atlama | gönderen — karşının adresini yazar | alan — kendi portunu yazar |
|---|---|---|
| 1 — video | terminal 1: `./publish.sh video.mp4 <TRACKER-IP>:1234` | terminal 2: `IN_PORT=1234 ./track.sh` |
| 2 — kutulu görüntü | terminal 2: `VIEW=<İZLEYİCİ-IP>:1235 ./track.sh` | terminal 3: `./view.sh 1235` |

Varsayılanlar `env.sh` içinde: `IN_PORT=1234`, `BIND=0.0.0.0`,
`VIEW=127.0.0.1:1235`. Tek seferlik değiştirmek için değişkeni komutun önüne yaz,
kalıcı istiyorsan `env.sh`'i düzenle.

**Hepsi tek makinedeyse hiçbirini yazmazsın** — varsayılanlar zaten `127.0.0.1`
gösteriyor, `./publish.sh` + `./track.sh` + `./view.sh` yeter. Adresler ancak
süreçler farklı makinelere dağılınca devreye girer
([Birden fazla makine](#5-birden-fazla-makine)).

Sık karışanlar:

* **"Terminal 1 zaten aynı makinede, neden orada port var?"** Çünkü gönderen o.
  UDP'de gönderen her zaman hedefin adresini yazar, aynı makinede bile — sadece o
  adres `127.0.0.1:1234` olduğu için varsayılan hallediyor ve sen yazmıyorsun.
* **"İzleyicinin portu terminal 2'de mi?"** Evet, `VIEW`'ün içinde. Tracker o
  porta yollar, izleyici o portu dinler; ikisi eşleşmezse izleyicide **siyah
  ekran** olur ve hiçbir hata mesajı çıkmaz.
* **"Terminal 2'de kaç port var?"** İki: `IN_PORT` (dinlediği) ve `VIEW`'ün portu
  (yolladığı). Aynı makinedeyken bunlar farklı olmak zorunda.
* **`VIEW=off ./track.sh`** — kutulu görüntüyü hiç yollamaz; terminal 3'e gerek
  kalmaz.

## 5. Birden fazla makine

Hangi ayarın nerede verildiği yukarıda:
[Portlar: iki atlama, dört ayar](#portlar-iki-atlama-dört-ayar). Burada sadece
makineler ayrıldığında değişenler var.

Kural değişmiyor — **gönderen tarafın karşıdakinin adresine ihtiyacı var, alan
tarafın hiçbir adrese ihtiyacı yok.** Yani tracker başka makinedeyse onun IP'sini
terminal 1'e, izleyici başka makinedeyse onun IP'sini terminal 2'ye yazarsın;
terminal 3'e hiçbir zaman IP yazılmaz, sadece port.

`BIND=127.0.0.1` sadece loopback'i dinler; başka makineden gelen her paket sessizce
atılır — hata da vermez. Bu yüzden varsayılan `0.0.0.0`.

Uçaktaki gerçek dağılım (Orin'de ekran yok, operatör yerde):

```bash
# ORIN'de:
VIEW=192.168.1.50:1235 ./track.sh --headless --bbox 588,220,54,131

# yer istasyonunda (192.168.1.50):
./view.sh 1235          # repo oradaysa
vlc udp://@:1235        # repo yoksa — VLC her yerde çalışır
```

Ekransız modda kutu fareyle seçilemez, `--bbox x,y,w,h` ile verilir. Gerçek
serviste bu kutu operatörden ayrı bir UDP kontrol kanalıyla gelir; bu repo o
kanalı içermez.

> **`--bbox` canlı yayında dikkatli kullan.** Yayına *ortadan* katılırsın: hangi
> karede başlayacağın belli değildir, dolayısıyla "0. karedeki" bir kutu genelde
> boş bir yere denk gelir ve tracker anında kaybeder. Sabit kutu ancak hedef
> büyük ve yavaşsa iş görür. Doğru yol pencereden seçmek; ekransız çalışacaksan
> kutuyu o anki görüntüye göre belirle.

Kendi IP'ni öğrenmek: `ip -4 addr` (Linux/Mac) ya da `ipconfig` (Windows).

## 6. Sorun giderme

| belirti | sebep |
|---|---|
| izleyicide siyah ekran | `--out`/`VIEW` adresi yanlış makineyi gösteriyor, ya da izleyicinin güvenlik duvarı UDP'yi kapatıyor. UDP'de bağlantı yok, hata da alamazsın |
| `Address already in use` | eski ffmpeg kalmış: `pkill -x ffmpeg` |
| `setup_stream.sh` video üretirken donmuş gibi | normalde ~6 sn sürer. Nadiren ffmpeg'in x264 işçileri kilitleniyor; script 120 sn sonra kendisi durup uyarır. `Ctrl-C` + tekrar çalıştır |
| kutu çizince hiçbir şey olmuyor | model daha yükleniyor olabilir; üstteki yazı `no target` olana kadar bekle. `--debug-mouse` her fare olayını yazar |
| `no publisher on :1234 yet` | yayıncı çalışmıyor ya da başka porta basıyor |
| tracker 30 fps'e yetişmiyor | normal — çıkıştaki "never reached the tracker" oranı kaç karenin atlandığını söyler |
| akış geliyor mu, kaba test | `ffmpeg -i udp://0.0.0.0:1235 -t 5 -f null -` |
| `engine not found` | motor üretilmemiş: `./setup_engine.sh` |
| `engine plan file across different models of devices` | motor başka cihazda/sürümde üretilmiş: `./setup_engine.sh --force` |
| `engine expects (1, 3, 224, 224), got ...` | motor sabit şekilli; bu repo B-224 içindir, başka varyantla kullanılamaz |
| doğrulama BASARISIZ dedi | `./setup_engine.sh --force`; yine olmuyorsa `TRACKER_KEY=lorat_b224 ./track.sh` ile torch'ta koş |

## 7. Ölçümler

### Model hızı (torch ile motor, aynı karelerde)

`install/verify_engine.py` ve `sot_benchmark`'ın UAV123 karşılaştırması,
Jetson AGX Orin / MAXN üzerinde:

| dizi | torch | TensorRT | hızlanma |
|---|---|---|---|
| UAV123 `car1`, 200 kare | 53.6 FPS | **101.5 FPS** | 1.89x |
| `test_target.mp4`, 199 kare | 52.4 FPS | **97.8 FPS** | 1.87x |

Kare başına: **19 ms → 10 ms**.

> Motor FPS'i koşudan koşuya 89-102 arasında değişebiliyor (GPU saati ve sıcaklık).
> torch tarafı 52-54'te oturmuş durumda, yani hızlanma her koşuda 1.7x-1.9x.

### Canlı hatta gerçek kazanç: 1.2x, 1.9x değil

Yukarıdaki 1.87x **modelin kendi hızı**. Canlı hatta beklemen gereken sayı bu
değil. Aynı `test_target.mp4` (1280×720 @30 fps) ffmpeg → UDP → tracker
hattından geçirildiğinde, `track.sh --headless` çıktısındaki `step`:

| | ortanca | ortalama | %10-%90 | 16 sn'de işlenen kare |
|---|---|---|---|---|
| torch | 21 ms | 23.1 ms | 21-27 ms | 175 |
| TensorRT | **18 ms** | **18.5 ms** | 16-23 ms | **211** |

Yaklaşık **1.2x**. Sebebi basit: motor **sadece modelin ileri geçişini**
devralıyor. Kare başına yapılan işin geri kalanı — SiamFC kırpması, maske,
`box_with_score_map` post-process'i, UDP'den gelen karenin çözülmesi — iki yolda
da aynı torch/OpenCV kodu ve aynı süreyi alıyor. Model 19 ms'den 10 ms'ye inse
bile, üstüne binen ~8 ms sabit maliyet değişmiyor.

Pratik karşılığı: 30 fps'lik bir akışta kare bütçesi 33 ms. torch 21-27 ms
harcıyor, motor 16-23 ms. İkisi de yetişiyor, ama motorun payı belirgin biçimde
daha rahat — aynı 16 saniyede 175 yerine 211 kare işlendi.

**Motoru daha büyük modellerde (L-224, L-378) veya kaskadda düşünüyorsan kazanç
oransal olarak büyür**, çünkü orada modelin payı toplam işin içinde çok daha
yüksek.

### Doğruluk

UAV123 `car1` üzerinde gerçek kutulara göre:

| | torch fp16 | TensorRT fp16 |
|---|---|---|
| ortalama IoU | 0.9316 | **0.9315** |

Fark on binde bir. İki yolun birbiriyle uyumu: ortalama IoU **0.9957**, en kötü
kare 0.9817. fp16 yuvarlamasının ölçülebilir bir bedeli çıkmadı.

### Kurulum ve hat

| | |
|---|---|
| motor üretimi | **~60 sn** (ONNX ~15 sn + trtexec ~56 sn) |
| motor yükleme | torch'tan hızlı — DINOv2 (346 MB) hiç okunmaz |
| model kurulumu (torch) | 5-10 sn (sıcak önbellek) |
| CUDA ısınması | ~1.5 sn, kurulumda önden ödenir |

> Uçtan uca gecikme (`lag`) motorla ortanca 19 ms ölçüldü, ama bu sayı kodek ve
> ağ tarafından da belirlenir; kendi kurulumunda `track.sh` çıkışındaki `lag`
> değerine bak.

## 8. Dizin yapısı

```
lorat-b224-trt-udp-orin/
├── setup_model.sh      # ADIM 1: model
├── setup_stream.sh     # ADIM 2: akış
├── setup_engine.sh     # ADIM 3: TensorRT motoru
├── publish.sh          # terminal 1
├── track.sh            # terminal 2
├── view.sh             # terminal 3
├── env.sh              # ortak yollar/ayarlar (diğerleri source eder)
├── requirements.txt
├── install/
│   ├── smoke_test.py     # setup_model.sh sonu: model kuruluyor mu
│   └── verify_engine.py  # setup_engine.sh sonu: motor torch ile aynı mı
├── src/                # inference + UDP kodu
│   ├── track_live.py         # UDP alıcı + pencere + kutu seçimi + geri yayın
│   ├── tracker_api.py        # tek model arayüzü (xywh)
│   ├── lorat_infer.py        # resmi LoRAT kodunu süren sarmalayıcı
│   ├── export_lorat_trt.py   # ONNX + trtexec: motoru üretir
│   ├── trt_lorat.py          # motoru çalıştırır (torch modelinin yerine geçer)
│   └── view_udp.py           # izleyici
├── third_party/        # setup_model.sh klonlar (git'te değil)
├── weights/
│   ├── lorat/            # setup_model.sh indirir (git'te değil)
│   └── lorat_trt/        # setup_engine.sh üretir (git'te değil)
└── videos/             # setup_stream.sh üretir (git'te değil)
```

`third_party/`, `weights/`, `venv/`, `videos/` ve `*.engine`/`*.onnx`
`.gitignore`'da: repo kod taşır, gigabaytlarca ağırlık ya da cihaza özel motor
değil.

## 9. Kaynaklar ve lisans

* **LoRAT** — Lin et al., *Tracking Meets LoRA*, ECCV 2024.
  <https://github.com/LitingLin/LoRAT>
* **DINOv2** sırt kemiği — Meta AI.


Bu repodaki tutkal kod (UDP hattı, seçim arayüzü, kurulum) buraya ait; üstkaynak
projelerin kendi lisansları `third_party/` altında geçerlidir.
