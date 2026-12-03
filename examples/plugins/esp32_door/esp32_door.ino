// Door sensor -> Apexio stream hub: on every open / close, one ext.door.state item and, on open, an event that
// wakes the cognition_sys2 (payload.source = "esp32_door"). Arduino-ESP32 with the ArduinoWebsockets and
// ArduinoJson (MessagePack) libraries; a reed switch between DOOR_PIN and GND.
//
// The hub must listen on the LAN (hub.host, which requires hub.tokens) and serves a connection only after a sub with
// one of its tokens. This sketch sends no command: give it a token with an empty issuer list,
// hub.tokens = {"DOOR_TOKEN": [], ...}.
#include <ArduinoJson.h>
#include <ArduinoWebsockets.h>
#include <WiFi.h>

const char* WIFI_SSID = "...";
const char* WIFI_PASS = "...";
const char* HUB = "ws://192.168.1.10:9100";
const char* HUB_TOKEN = "DOOR_TOKEN";
const int DOOR_PIN = 4;

websockets::WebsocketsClient hub;
int lastOpen = -1;
unsigned long seq = 0;

void sendMsgpack(JsonDocument& doc) {
  String out;
  serializeMsgPack(doc, out);
  hub.sendBinary(out.c_str(), out.length());
}

void put(const char* channel, JsonDocument& value) {
  JsonDocument doc;
  doc["op"] = "put";
  doc["ch"] = channel;
  doc["step"] = -1;  // the hub stamps the robot's current step
  doc["value"] = value;
  sendMsgpack(doc);
}

void connectHub() {
  while (!hub.connect(HUB)) delay(1000);
  JsonDocument doc;  // the token; its own channel is all this device asks to hear back
  doc["op"] = "sub";
  doc["token"] = HUB_TOKEN;
  doc["since"] = "now";
  doc["patterns"].add("ext.door.state");
  sendMsgpack(doc);
}

void setup() {
  pinMode(DOOR_PIN, INPUT_PULLUP);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) delay(200);
  connectHub();
}

void loop() {
  if (!hub.available()) connectHub();
  hub.poll();
  int open = digitalRead(DOOR_PIN) == HIGH;  // the reed switch opens with the door
  if (open == lastOpen) {
    delay(50);
    return;
  }
  lastOpen = open;
  JsonDocument state;
  state["open"] = (bool)open;
  put("ext.door.state", state);
  if (open) {
    JsonDocument event;
    event["__dc__"] = "Event";
    event["id"] = String("door-") + String(millis()) + "-" + String(seq++);
    event["kind"] = "review";
    event["step"] = -1;
    event["text"] = "The tea room door opened";
    event["payload"]["source"] = "esp32_door";
    put("system.event", event);
  }
}
