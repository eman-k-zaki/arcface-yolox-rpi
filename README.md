# ArcFace + YOLOX Attendance — نسخة Raspberry Pi (C++)

نظام حضور وانصراف بالوش: **كشف الوش (SCRFD) ← التعرف (ArcFace R50) ← كشف التزييف/صورة أو موبايل (MiniFASNet) ← كشف الأغراض (YOLOX-Nano)**،
وبيسجّل الحضور في `attendance.csv` و`attendance_details.csv` و`master_recognition_log.csv` وتقرير `attendance_report.xlsx`.
نفس الموديلات ونفس الـ `face_gallery.bin` (الـ 9 أشخاص) — اتشالت كل حاجة خاصة بـ Windows وبقى المشروع للراسبيباي بس.

## المطلوب
| | |
|---|---|
| الجهاز | Raspberry Pi 4 أو 5 (يفضّل 4GB+) |
| النظام | **Raspberry Pi OS 64-bit** (Bookworm أو أحدث). نسخة الـ 32-bit مش هتشتغل. |
| الكاميرا | Pi Camera Module (CSI) **أو** كاميرا USB — البرنامج بيكتشف النوع لوحده |
| إنترنت | مرة واحدة وقت التثبيت (تحميل الحزم + ONNX Runtime) |

## التثبيت (أمر واحد)
```bash
git clone https://github.com/<USERNAME>/<REPO>.git
cd <REPO>
bash scripts/install_pi.sh
```
السكريبت بيعمل كل حاجة بالترتيب: يثبّت الحزم ← ينزّل ONNX Runtime المناسب لـ aarch64 ← يجمّع موديل ArcFace من الأجزاء ويتحقق منه بـ SHA-256 ← يبني البرنامج ← **يشغّل اختبار ذاتي** ← يختبر الكاميرا.
لو وقف في أي خطوة بيكتب سبب واضح، وتقدر تشغّله تاني (بيكمل من حيث وقف). ملحوظة: بنكتب `bash scripts/install_pi.sh` عمدًا — لو الملفات اترفعت من Windows ممكن تضيع صلاحية التنفيذ، والسكريبت بيرجّعها لباقي السكريبتات. البناء بياخد كام دقيقة على الراسبيباي.

## التشغيل
```bash
./scripts/run.sh                 # مع شاشة موصّلة (بيفتح نافذة)
./scripts/run.sh --no-window     # من خلال SSH بدون شاشة
DISPLAY=:0 ./scripts/run.sh      # من SSH لكن عرض النافذة على شاشة الراسبي
./scripts/run.sh --help          # كل الخيارات
```
اضغط `q` في النافذة (أو `Ctrl+C`) للخروج — وقتها بيقفل الجلسات المفتوحة ويكتب تقرير الـ Excel.
أول تشغيل بياخد كام ثانية لتحميل الموديلات، وبعدها فترة "warm-up" 3 ثواني بيعرض فيها بس من غير تسجيل.

## الأداء — إيه اللي اتعمل علشان يبقى سريع
* **الكاميرا في خيط لوحدها** وبتحتفظ بآخر فريم بس ← مفيش تأخير (lag)، والصورة على الشاشة مبتهنجش حتى لو التعرف أبطأ.
* **التعرف في خيط تاني** ← الشاشة بتفضل تتحرك بسرعة الكاميرا.
* **ArcFace (أتقل خطوة) مش بيتحسب كل فريم**: بيتحسب للوش الجديد، وبعد كده يتأكد كل 3 فريمات. لو الهوية مش مؤكدة أو الوش اتحرك كتير بيرجع يحسب كل فريم، وتسجيل الحضور مازال محتاج 3 نتائج متطابقة جديدة. (`--reverify 1` بيرجّعه زي الأصلي بالظبط.)
* **YOLOX كل 3 دورات** (`--objects-every N` أو `--no-objects`).
* **كل موديلات ONNX على Thread-pool واحد** بدل 7 مجموعات بتتخانق على الـ 4 cores.
* كاميرا الـ CSI بتتقرأ عن طريق `rpicam-vid` (MJPEG) — أسرع وأثبت من GStreamer.

**قيس السرعة على جهازك:**
```bash
./build/arcface_live --selftest
```
بيطبع زمن كل مرحلة (الكاشف، ArcFace، الـ liveness، YOLOX) والـ FPS المتوقع. خيارات لو عايز سرعة أكتر: `--det-size 256`، `--width 480 --height 360`، `--reverify 5`، `--no-objects`.

## الكاميرا
```bash
./scripts/check_camera.sh        # بيعرض الكاميرات اللي الراسبي شايفها وبيحفظ صورة اختبار في /tmp/camera_test.jpg
./scripts/run.sh --backend rpicam      # Pi Camera Module
./scripts/run.sh --backend opencv --camera 0   # كاميرا USB (غيّر الرقم لو لازم)
```
الوضع `auto` (الافتراضي) بيجرّب: `rpicam-vid` ← GStreamer ← كاميرا USB.

## إضافة / تعديل أشخاص
حط صور كل شخص في `Known_faces/<الاسم>/*.jpg` ثم:
```bash
./build/enroll --faces Known_faces --models models --out face_gallery.bin
```

## لو حصلت مشكلة
| الرسالة / العَرَض | الحل |
|---|---|
| `32-bit Raspberry Pi OS detected` | اعمل Flash لـ Raspberry Pi OS **64-bit** |
| `no picture from rpicam-vid` / `no cameras available` | تأكد من توصيل الشريط (والجهاز مقفول)، وشغّل `rpicam-hello --list-cameras`، واقفل أي برنامج تاني بيستخدم الكاميرا |
| `rpicam-vid / libcamera-vid not installed` | `sudo apt install rpicam-apps` |
| `Could not open any camera` | `./scripts/check_camera.sh` وجرّب `--camera N` أو `--backend opencv` |
| `Cannot open a window` | شغّل بدون شاشة: `--no-window` |
| بطيء | `./build/arcface_live --selftest` ثم الخيارات اللي فوق؛ وتأكد إن الراسبي متبرّد (لو حرارته عالية بيقلّل السرعة) |
| `Model file not found` | شغّل `bash scripts/install_pi.sh` تاني (بيصلّح الموديلات) |

## حالة الاختبار (بصراحة)
اتجرّب على **Linux x64**: البناء من الصفر عن طريق `install_pi.sh`، الاختبار الذاتي، التشغيل على فيديو، التشغيل الحي بكاميرا `rpicam-vid` وهمية، نافذة العرض، حالات الفشل (كاميرا ناقصة/موديل ناقص)، والإغلاق النضيف. نتيجة التسجيل (الاسم + LIVE) طابقت النسخة الأصلية.
**لم يُجرَّب على راسبيباي وكاميرا حقيقية** — فلو ظهر أي خطأ أول تشغيل ابعت آخر 20 سطر من المخرجات (ومحتوى `/tmp/arcface_rpicam.log` لو الكاميرا هي المشكلة).

## خصوصية وتراخيص
* `face_gallery.bin` فيه بصمات وجوه حقيقية لأشخاص بأسمائهم ← **خلّي المستودع Private**. ملفات الحضور (`*.csv`, `*.xlsx`) وصور `Known_faces/` مستبعدة تلقائيًا بـ `.gitignore`.
* موديلات InsightFace (`det_10g`, `w600k_r50`) مسموحة للأغراض البحثية/غير التجارية فقط. MiniFASNet وYOLOX بترخيص Apache-2.0.
