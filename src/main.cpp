#include <Arduino.h>
#include <BLEDevice.h>

const char *NAME = "RSSI-TX";  // the receiver only listens for this name

#ifdef SENDER
// Advertises its name every 20 ms at fixed transmit power.
void setup() {
  BLEDevice::init(NAME);
  BLEDevice::setPower(ESP_PWR_LVL_P9);
  BLEAdvertisementData data;
  data.setName(NAME);
  BLEAdvertising *adv = BLEDevice::getAdvertising();
  adv->setAdvertisementData(data);
  adv->setMinInterval(0x20);  // units of 0.625 ms -> 20 ms
  adv->setMaxInterval(0x20);
  adv->start();
}

void loop() {}

#else
// Prints "millis,rssi" for every advertisement it hears from the sender.
class OnResult : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice d) override {
    if (d.haveName() && d.getName() == NAME) {
      Serial.printf("%lu,%d\n", millis(), d.getRSSI());
    }
  }
};

BLEScan *scan;

void setup() {
  Serial.begin(115200);
  BLEDevice::init("");
  scan = BLEDevice::getScan();
  scan->setAdvertisedDeviceCallbacks(new OnResult(), true);  // true: report every packet, not just the first
  scan->setInterval(100);
  scan->setWindow(100);  // listen all the time
}

void loop() {
  scan->start(1, false);  // scan 1 s, then start again
  scan->clearResults();
}
#endif
