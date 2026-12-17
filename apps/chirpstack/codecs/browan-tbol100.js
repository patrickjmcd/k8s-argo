// Browan TABS Object Locator TBOL100 (US915), ChirpStack v4 codec.
// Port 136, 11 bytes. Layout from the TABS object-locator docs as used by
// the TTN forum decoder (thread 24276), checked against its example payload
// 08FE3962FF010E78BACA5B -> 3.9 V, 25 C, -33.423518, -70.600072, 16 m.
// The status-bit meanings are not confirmed against Browan's manual: the raw
// status byte is included so they can be checked. Bit 4 is not set when there
// is no fix (it sends 0, 0), so 0, 0 also counts as no fix.
function signed(value, bits) {
  var sign = 1 << (bits - 1);
  return (value & sign) ? value - (1 << bits) : value;
}
function u32le(b, i) {
  return (b[i] | (b[i + 1] << 8) | (b[i + 2] << 16) | (b[i + 3] << 24)) >>> 0;
}
function decodeUplink(input) {
  var b = input.bytes;
  if (input.fPort !== 136) {
    return { data: { port: input.fPort }, warnings: ["unhandled fPort " + input.fPort] };
  }
  if (b.length < 11) {
    return { errors: ["expected 11 bytes on port 136, got " + b.length] };
  }
  var lat = signed(u32le(b, 3) & 0x0fffffff, 28) / 1e6;
  var lonRaw = u32le(b, 7);
  var lon = signed(lonRaw & 0x1fffffff, 29) / 1e6;
  // Without a fix the tracker sends 0, 0 and doesn't set bit 4, so treat
  // either as no fix (seen Dec 2026: 0, 0 with status bit 4 clear).
  var noFix = (b[0] & 0x10) !== 0 || (lat === 0 && lon === 0);
  var data = {
    status: b[0],
    button: (b[0] & 0x01) !== 0,
    moving: (b[0] & 0x02) !== 0,
    gnss_fix: !noFix,
    battery: (25 + (b[1] & 0x0f)) / 10,
    battery_capacity: Math.round(100 * ((b[1] >> 4) & 0x0f) / 15),
    temperature: (b[2] & 0x7f) - 32,
    accuracy: 1 << (((b[10] >> 5) & 0x07) + 2)
  };
  if (!noFix) {
    data.latitude = lat;
    data.longitude = lon;
  }
  return { data: data };
}
