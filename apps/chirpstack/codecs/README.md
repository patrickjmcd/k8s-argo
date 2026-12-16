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
