# ChirpStack device-profile codecs

The codecs live in ChirpStack's database (Device profiles → Codec), not in
this repo. This folder records exactly where each one came from so a profile
can be rebuilt. The upstream files are not copied here: the TTN device
repository has no license file, and this repo is mirrored publicly.

ChirpStack v4 runs codecs in JavaScript strict mode and calls the same
`decodeUplink(input)` entry point as TTN, so TTN codecs work once any
undeclared variables are declared.

## Tektelic TUNDRA (device profile "Tektelic Tundra")

- Upstream: [vendor/tektelic/decoder_tundra_sensor.js](https://github.com/TheThingsNetwork/lorawan-devices/blob/0a2aab595afd2664e8d87bc6c44405f3be1e1013/vendor/tektelic/decoder_tundra_sensor.js)
  at commit `0a2aab595afd2664e8d87bc6c44405f3be1e1013`
  (sha256 `9be86b309100950c01e310fc1ec8d84adf0917d1a8ebe47fee3a110d5d7777ea`).
- Patch: `tektelic-tundra.patch` adds `var` to two undeclared variables
  (`i` in `byteArrayToArray`, `downlink_fcnt` on port 101). Without it every
  uplink fails with `UPLINK_CODEC ... i is not defined`.
  Patched sha256 `1bdde14a7c1afe3221ef9d76af0066391f5a2780648d3a5106186461d37aad21`.
- Rebuild:
  ```bash
  curl -sO https://raw.githubusercontent.com/TheThingsNetwork/lorawan-devices/0a2aab595afd2664e8d87bc6c44405f3be1e1013/vendor/tektelic/decoder_tundra_sensor.js
  patch decoder_tundra_sensor.js < tektelic-tundra.patch
  ```
- Fields used by Home Assistant: `ambient_temperature` (°C),
  `relative_humidity` (%), `battery` (V). Each hourly report is two uplinks;
  the second has no temperature.

## Browan TBHV110 IAQ (device profile "Browan TBHV110")

- Upstream: [vendor/browan/tbhv110.js](https://github.com/TheThingsNetwork/lorawan-devices/blob/d9c0ccb8594b537bd311711421b0ad7cc08190cf/vendor/browan/tbhv110.js)
  at commit `d9c0ccb8594b537bd311711421b0ad7cc08190cf`
  (sha256 `21ee6ded542cddc205d5b44f55b85e40c7ef16ba21704274f62d7a4dad5ec39f`).
  Used unchanged: no undeclared variables.
- Port 103 fields: `temperature`, `humidity`, `eco2` (ppm), `voc`, `iaq`,
  `battery` (V), `temperatureBoard`. Other ports return "unknown FPort"
  (logged as a codec error; harmless).
- Join: on this LoRaWAN 1.0.x network, put the label's NwkKey in ChirpStack's
  Application key field.

## Kuando Busylight IoT (device profile "Kuando Busylight")

- Upstream: [vendor/plenom/busylight.js](https://github.com/TheThingsNetwork/lorawan-devices/blob/8c11678eaaa9e8607dcb49c0db51306ee653c637/vendor/plenom/busylight.js)
  at commit `8c11678eaaa9e8607dcb49c0db51306ee653c637`
  (sha256 `b235003c250ba4fa25d9f88fc759a1f4320f664f836f3559e0cabaa3bbbb3be7`).
- Patch: `kuando-busylight.patch` declares `byteArrayToLong` as a function
  (upstream assigns an undeclared global, which strict mode rejects when the
  codec loads, breaking every uplink and downlink).
  Patched sha256 `7111d32ebd8482de706b388c560b69006ccd9d5b1df1bb2bd8f5e315b06dc6ee`.
- Profile: LoRaWAN 1.0.3, RP001-1.0.3-RevA, OTAA, **Class C** (it listens all
  the time, so color changes arrive within seconds).
- Downlink: fPort 15, 5 bytes `[red, blue, green, ontime, offtime]` (note blue
  before green; ontime 255 / offtime 0 = steady). `encodeDownlink` takes
  `{red, blue, green, ontime, offtime}`, so MQTT commands can send `object`.

## Browan TABS Object Locator TBOL100 (device profile "Browan TBOL100")

- `browan-tbol100.js` is our own decoder (no TTN codec exists). Port 136,
  11 bytes: status, battery, temperature, latitude (28-bit signed, 1e-6),
  longitude (29-bit signed, 1e-6) with accuracy in its top 3 bits. Checked
  against the example in TTN forum thread 24276. The status bits (button,
  moving, no-GNSS-fix) are not confirmed against Browan's manual; the raw
  `status` byte is kept so they can be checked against real uplinks.
- Profile: TABS defaults, LoRaWAN 1.0.3, RP001-1.0.3-RevA, OTAA, Class A.
  Same JoinEUI/NwkKey note as the TBHV110.
