# Error Analysis

- Total predictions: 4,012
- Misclassified: 1,385
- Error rate: 34.5%

## Most confused label pairs

| Actual | Predicted | Count |
|---|---|---:|
| neutral | positive | 353 |
| neutral | negative | 343 |
| positive | neutral | 221 |
| negative | neutral | 156 |
| neutral | question | 117 |
| positive | negative | 72 |
| negative | positive | 57 |
| question | neutral | 26 |
| positive | question | 15 |
| negative | question | 14 |

## Error rate by text length

| Characters | Errors | Reviews | Error rate |
|---|---:|---:|---:|
| 0-25 | 596 | 1441 | 41.4% |
| 26-50 | 328 | 877 | 37.4% |
| 51-100 | 220 | 727 | 30.3% |
| 101-200 | 129 | 509 | 25.3% |
| 201+ | 112 | 458 | 24.5% |

## Hard cases

- `neutral` → `positive` (29.0%): ขอจองน้ำซุปต้มยำ
- `negative` → `positive` (29.7%): ใช้นาวารา มา 4 ปี ไมวิ่ง 110000 นิดๆ เทอร์เบอร์พังแล้วเมื่อวานนี้ ทำไมเทอร์โบนาวารามันกากจังครับ
- `positive` → `negative` (30.1%): หน้าใครกันน้า..ที่นุ่มเด้งแบบเจลลี่?!? ก็หน้าซิสนี่แหละค่ะ เพราะอะไรหรอคะ ก็เพราะ การ์นิเย่ ซากุระ ไวท์ อควา เจลลี่ เอสเซนส์ ที่บันดาลให้หน้านุ่ม เด้ง ฉ่ำน้ำ อมชมพู ดุจกลีบดอกซากุระ ไม่เชื่อลองดิ ลองเลย แล้วจะรู้ว่าแก้มนุ่มเด้งกว่าเจลลี่เนี่ยมันเรื่องจริง!
- `negative` → `neutral` (30.4%): ที่เปิดให้จองไว้ป่านนี้ยังไม่ได้ และยังเก็บค่าส่งด้วย แล้วทำไมซื้อที่ยังร้านมีส่วนลดอีก หมายความว่าไงค่ะ
- `neutral` → `negative` (30.5%): ใกล้สิ้นปีตำรวจเขาจะขยันหน่อยครับทำยอด
- `neutral` → `positive` (30.9%): จะดีเหรอ?
- `negative` → `neutral` (31.0%): จะเปียกแค่ไหน ก็ไม่ต้องกังวล #MaybellineThailand
- `neutral` → `negative` (31.0%): พิมพ์มาตอนส่องกระจกหรอ 55555555
- `negative` → `neutral` (31.0%): นมเจ้าปัญหา ฉันหมดกับเธอตั้งกี่บาทแล้ว!
- `neutral` → `negative` (31.2%): เมลไม่มีของศรีจันทร์ส่งมาคะ

## Possible reasons

- Thai slang and creative spelling create sparse or unseen tokens.
- Mixed-sentiment reviews force one label onto multiple opinions.
- Question and neutral messages can overlap when context is absent.
- Sarcasm, omitted subjects, and external image context are not recoverable from text alone.
- Short reviews provide little lexical evidence; very long reviews may contain conflicting sentiment.
