"""One-zone BOPTEST heating case, advanced locally through FMI 2.0."""
import csv
import errno
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from fmpy import extract, read_model_description
from fmpy.fmi2 import FMU2Slave

MODEL = Path("data/boptest/wrapped.fmu")
DIGEST = "674b9500c1c89fdbec64f2c053af8ddcd06afebe63bd7c1b7fc708692a11863e"
DAY = 86400
STEP = 900
SIGNALS = ("reaTZon_y", "weaSta_reaWeaTDryBul_y", "oveHeaPumY_y",
           "reaPHeaPum_y", "reaPFan_y", "reaPPumEmi_y")


class Building:
    def __init__(self):
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != DIGEST:
            raise ValueError(f"Unexpected BOPTEST model at {MODEL}")
        folder = MODEL.parent.resolve() / DIGEST
        if not folder.is_dir():
            with TemporaryDirectory(dir=folder.parent) as temp:
                staging = Path(temp) / "model"
                extract(str(MODEL), unzipdir=str(staging))
                try:
                    staging.rename(folder)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not folder.is_dir():
                        raise
        model = read_model_description(str(MODEL), validate=False)
        refs = {var.name: var.valueReference for var in model.modelVariables}
        self.inputs = refs["oveHeaPumY_activate"], refs["oveHeaPumY_u"]
        self.outputs = [refs[name] for name in SIGNALS]
        self.compressor_on_ref = refs["mod.heaPum.com.isOn"]
        self.fmu = FMU2Slave(guid=model.guid, unzipDirectory=str(folder),
                             modelIdentifier=model.coSimulation.modelIdentifier, instanceName="building")
        self.fmu.instantiate()
        with (folder / "resources/dataFromModel.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.schedule = np.array([[float(r[key]) for key in ("time", "LowerSetp[1]", "UpperSetp[1]")]
                                  for r in rows])
        self.started = False

    def reset(self, start_day):
        if self.started:
            self.fmu.terminate()
            self.fmu.reset()
        self.time = (start_day - 1) * DAY
        self.fmu.setupExperiment(startTime=self.time)
        self.fmu.enterInitializationMode()
        self.fmu.exitInitializationMode()
        self.started = True
        for _ in range(DAY // STEP):
            self.fmu.doStep(self.time, STEP)
            self.time += STEP
        self.values = self.fmu.getReal(self.outputs)

    def band(self):
        index = self.schedule[:, 0].searchsorted(self.time, side="right") - 1
        return self.schedule[index, 1:] - 273.15

    def state(self):
        zone, outdoor, previous = self.values[:3]
        lower, _ = self.band()
        return np.clip([(21 - (zone - 273.15)) / 3, ((outdoor - 273.15) - 3) / 12,
                        2 * previous - 1, (lower - 18) / 3], -1, 1).astype(np.float32)

    def step(self, action=None, *, monitor_compressor=False):
        """One 15-minute decision, three 5-minute readings for integration."""
        lower, upper = self.band()
        previous = self.values[2]
        if monitor_compressor:
            was_on, = self.fmu.getBoolean([self.compressor_on_ref])
            starts = 0
        self.fmu.setBoolean([self.inputs[0]], [action is not None])
        if action is not None:
            if not 0 <= action <= 1:
                raise ValueError(f"Invalid modulation {action}")
            self.fmu.setReal([self.inputs[1]], [float(action)])
        energy = discomfort = overheating = underheating = 0.0
        for _ in range(3):
            old_temp = self.values[0] - 273.15
            self.fmu.doStep(self.time, STEP // 3)
            self.time += STEP // 3
            self.values = self.fmu.getReal(self.outputs)
            if monitor_compressor:
                is_on, = self.fmu.getBoolean([self.compressor_on_ref])
                starts += int(is_on and not was_on)
                was_on = is_on
            zone = self.values[0] - 273.15
            energy += sum(self.values[3:]) / 1000 / 12
            for sample in (old_temp, zone):
                discomfort += max(0, lower - sample, sample - upper) / 24
                overheating += max(0, sample - upper) / 24
                underheating += max(0, lower - sample) / 24
        row = dict(time_s=self.time, zone_c=zone, outdoor_c=self.values[1]-273.15,
                    lower_c=lower, upper_c=upper, modulation=self.values[2],
                    electric_kw=sum(self.values[3:])/1000, energy_kwh=energy,
                    discomfort_kh=discomfort, overheating_kh=overheating, underheating_kh=underheating,
                    variation=abs(self.values[2]-previous))
        if monitor_compressor:
            row["compressor_starts"] = starts
        return row

    def close(self):
        if self.started:
            self.fmu.terminate()
        self.fmu.freeInstance()
