package com.voiceguard.app;

import android.os.Bundle;

import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(E7aPlugin.class);      // on-device E7a model (ONNX Runtime)
        super.onCreate(savedInstanceState);
    }
}
