package com.github.mklkj.homrify

import android.app.Application
import timber.log.Timber

class Homrify : Application() {

    override fun onCreate() {
        super.onCreate()
        Timber.plant(Timber.DebugTree())
    }
}
