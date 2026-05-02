from axopy.experiment import Experiment
from axopy.task import Task
from axopy.pipeline import (Windower, Pipeline, Filter,
                            FeatureExtractor, Ensure2D, Block)
from axopy.gui.canvas import Canvas, Circle, Cross, Text
from axopy.storage import TrialWriter
from configparser import ConfigParser
from argparse import ArgumentParser
import numpy as np
from numpy import matlib
from axopy import timing
from win_precise_time import _t as wpt
import pandas as pd
from scipy import signal
from datetime import datetime
from pytrigno import QuattroEMG
import serial
from axopy import util
import configparser
from axopy.daq import Keyboard, NoiseGenerator
from math import ceil
from time import sleep
import os
import time
import csv
import zmq, json, math
import winsound

# TODO: In the CSV output also saved self.pickedup



class DotTask(Task):

    ## Initializes the pipelines and extra functions
    def __init__(self, pipeline, exppath):
        print('__init__ start')
        self.prepare_config(exppath)
        super(DotTask, self).__init__()
        self.pipeline = pipeline
        self.advance_block_key = util.key_return
        self._awaiting_key = True
        self.prepare_socket()
        print('__init__ complete')

    def key_press(self, key):
        super(DotTask, self).key_press(key)
        if key == util.key_escape:          # EXIT
            self.finish()
        elif key==util.key_1:               # Flag prev trial as dropped
            self.dropped = 1
            self.databin[self.trial.attrs['trial']-1]['dropped?'] = 1
        elif key==util.key_2:               # End trial early
            self.finish_trial()
        elif key==util.key_3:               # Restart current trial
            self.restart = True
            self.finish_trial()
        elif key==util.key_space:           # Run trial
            self.proceed = True
        if self._awaiting_key == True and key == util.key_space:
            self._awaiting_key = False
            self.trial_start_time = time.perf_counter()
            if (self.trial.attrs['trial'] == 0):
                self.syncPulse_start = time.perf_counter()
                self.syncPulseData = []
                self.t_ns_cam = math.nan
                print("SYNC PULSE START")
                self.connect(self.daqstream.updated, self.syncPulse)
            else:
                winsound.PlaySound('beep_1000Hz_200ms.wav',1)
                self.connect(self.daqstream.updated, self.update)
    ## Prepares save locations and filenames

    def prepare_daq(self, daqstream):
        self.daqstream = daqstream
        self.daqstream.start()

    def syncPulse(self):
        if time.perf_counter() - self.syncPulse_start <= 1:
            self.pulse.show()
            self.pulse_bool = 1
        elif 1 < time.perf_counter() - self.syncPulse_start <= 2:
            self.pulse.hide()
            self.pulse_bool = 0
        elif 2 < time.perf_counter() - self.syncPulse_start <= 3:
            self.pulse.show()
            self.pulse_bool = 1
        elif 3 < time.perf_counter() - self.syncPulse_start <= 4:
            self.pulse.hide()
            self.pulse_bool = 0
        elif 4 < time.perf_counter() - self.syncPulse_start <= 5:
            self.pulse.show()
            self.pulse_bool = 1
        elif 5 < time.perf_counter() - self.syncPulse_start <= 6:
            self.pulse.hide()
            self.pulse_bool = 0
        elif 6 < time.perf_counter() - self.syncPulse_start:
            self.disconnect(self.daqstream.updated, self.syncPulse)
            self.syncPulse_wrap()

        try:
            self.msg_cam = self.sub_cam.recv_json(flags=zmq.NOBLOCK)
            self.t_ns_cam = self.msg_cam['t_ns']
        except zmq.Again:
            pass
        
        pulsedata = [time.perf_counter(), self.t_ns_cam, self.pulse_bool]
        self.syncPulseData.append(pulsedata)

    
    def syncPulse_wrap(self):
        print(self.syncPulseData)
        syncpulse_file = "data\\" + self.PARTICIPANT_NAME + "\\day" + self.DAY + "\\block" + str(self.trial.attrs['block']) + "_SyncPulse.csv"
        df_sync = pd.DataFrame(self.syncPulseData, columns=["TimeHost", "TimeCam", "SyncVisible"])
        df_sync.to_csv(syncpulse_file, index=False)
        print("SYNC PULSE FINISHED")
        winsound.PlaySound('beep_1000Hz_200ms.wav',1)
        self.connect(self.daqstream.updated, self.update)

    def prepare_socket(self):
        self.ctx_arm = zmq.Context()
        self.sub_arm = self.ctx_arm.socket(zmq.SUB)
        self.sub_arm.setsockopt(zmq.CONFLATE, 1)
        self.sub_arm.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sub_arm.connect("tcp://127.0.0.1:8999")

        self.ctx_cam = zmq.Context()
        self.sub_cam = self.ctx_cam.socket(zmq.SUB)
        self.sub_cam.setsockopt(zmq.CONFLATE, 1)
        self.sub_cam.setsockopt_string(zmq.SUBSCRIBE, "")
        self.sub_cam.connect("tcp://127.0.0.1:8998")
 
        self.pub_cam = self.ctx_cam.socket(zmq.PUB)
        self.pub_cam.bind("tcp://127.0.0.1:8997")

        self.pub_arm = self.ctx_arm.socket(zmq.PUB)
        self.pub_arm.bind("tcp://127.0.0.1:8996")
        print("Socket setup complete")

    def prepare_config(self, exppath):
        self.configini = ConfigParser()
        self.exppath = exppath
        configpath = os.path.join(exppath, r'config.ini')
        self.configini.read(configpath)

        self.PARTICIPANT_NAME = self.configini.get('general', 'subject_name')
        self.DAY = self.configini.get('general', 'day')
        self.answerReady = 0
        self.reversalCount = 0

        self.pw = 50
        self.databin = []

        if not os.path.exists(exppath+"\\data\\" + self.PARTICIPANT_NAME + "\\day" + self.DAY):
            os.makedirs(exppath+"\\data\\" + self.PARTICIPANT_NAME + "\\day" + self.DAY)

    ## Prepares the graphic overlay and visual stimuli
    def prepare_graphics(self, container, delay=1):
        print('prepare_graphics start')
        self.canvas = Canvas()
        container.set_widget(self.canvas)
        self.pulse = Circle(1, color="#BE0A0A")
        self.canvas.add_item(self.pulse)
        self.pulse.hide()
        print('prepare_graphics complete')




    def prepare_design(self, design):
        self.trial_iter = 0
        self.block_iter = 0
        for j in range(0, 6):
            self.block = design.add_block()
            for i in range(0, 20):
                self.block.add_trial({
                    'droppped': 0
                })


    ## Starts the trial and connects to the updater with a delay specific to the trial number
    def run_trial(self, trial):
        self.trial_data = []
        print('run_trial start')
        self.restart = False
        self.proceed = False
        self.dropped = 0
        self.pickedUp = 0
        print("Block: ", self.trial.attrs['block'], " Trial: ", self.trial.attrs['trial'])
        print("Press SPACE to begin trial")

        # if(self.alreadyRunning == 0):
        #     self.connect(self.daq_fast.updated, self.update_fast)
        #     self.alreadyRunning = 1
        self._awaiting_key = True
        self.msg_arm = {"type": "ARM", "pos": math.nan, "emgProc": [math.nan, math.nan], "t_ns": math.nan}
        self.msg_cam = {"type": "CAM", "gazePos": [math.nan, math.nan], "frame": math.nan, "t_ns": math.nan,}
        self.arm_pos = self.msg_arm['pos']
        self.emg_proc = self.msg_arm['emgProc']
        self.t_ns_arm = self.msg_arm['t_ns']
        self.gaze_pos = self.msg_cam['gazePos']
        self.video_frame = self.msg_cam['frame']
        self.t_ns_cam = self.msg_cam['t_ns']

    ## Updates the stick data
    def update(self, data):
        self.data_noise = self.pipeline.process(data)
        msg_pub = {"Trial": 1, "t_ns": time.perf_counter()}
        self.pub_cam.send_json(msg_pub)
        try:
            self.msg_arm = self.sub_arm.recv_json(flags=zmq.NOBLOCK)
            self.arm_pos = self.msg_arm['pos']
            self.emg_proc = self.msg_arm['emgProc']
            self.t_ns_arm = self.msg_arm['t_ns']
        except zmq.Again:
            pass
        try:
            self.msg_cam = self.sub_cam.recv_json(flags=zmq.NOBLOCK)
            self.gaze_pos = self.msg_cam['gazePos']
            self.t_ns_cam = self.msg_cam['t_ns']
        except zmq.Again:
            pass
        self.t_ns_host = time.perf_counter()

        if self.arm_pos < 1700:
            self.pickedUp = 1
        
        if self.arm_pos >= 1700 and self.pickedUp == 1:
            self.finish_trial()
        
        try:
            toPrint = [self.arm_pos, self.emg_proc, self.gaze_pos, self.pickedUp, self.t_ns_host, self.t_ns_arm, self.t_ns_cam]
        except:
            print("ERROR")
        self.trial_data.append(toPrint)
        # print(toPrint)
    
    def finish_block(self):
        """Finishes the block and starts the next one.

        Override if you need to do some cleanup between blocks.
        """
        print("END OF BLOCK. PLEASE PRESS ENTER TO CONTINUE!")
        self.next_block()


    ## Cleans up trial
    def finish_trial(self):
        self.trial_finish_time = time.perf_counter()
        df = pd.DataFrame(self.trial_data, columns=["ArmPos", "EMGProc", "GazePos", "PickedUp?", "TimeHost", "TimeArm", "TimeCam"])
        if self.restart == False:
            self.databin.append({'block': self.trial.attrs['block'],
                                 'trial': self.trial.attrs['trial'],
                                 'dropped?': self.dropped,
                                 'duration': self.trial_finish_time - self.trial_start_time})
            

            filename_string = "data\\" + self.PARTICIPANT_NAME + "\\day" + self.DAY + "\\" + str(self.trial.attrs['block']) + "_" + str(self.trial.attrs['trial']) + ".csv"
            filename_string2 = "data\\" + self.PARTICIPANT_NAME + "\\day" + self.DAY + "\\" + "trialattrs.csv"
            df.to_csv(filename_string, index = False)
            df2 = pd.DataFrame(self.databin)
            df2.to_csv(filename_string2, index = False)

            self.next_trial()
        else:
            self.run_trial(self.trial)


        self.disconnect(self.daqstream.updated, self.update)
        print('finish_trial complete')


    ## Cleans up whole script and saves the data    
    def finish(self):
        self.daqstream.stop()
        # To counteract the final subtraction, we add 100us to the pulse width and an extra 50us to ensure detection

        sleep(1)
        self.finished.emit()


    #
    # def key_press(self, key):
    #
    #     print('starting key_press')
    #
    #     if key == util.key_escape:
    #         self.finish()
    #     else:
    #         super().key_press(key)
    #
    #     print('key_press complete')

def run(daq, subject, pipeline=None, exppath=None, **kwargs):
    # run an experiment with just an oscilloscope task
    Experiment(daq=dev, subject=subject).run(DotTask(pipeline, exppath))



if __name__ == '__main__':
    pipeline = Pipeline([Windower(1)])

    # dev = Keyboard(rate=10000, keys=list('fj'))
    parser = ArgumentParser()
    source = parser.add_mutually_exclusive_group(required = False)
    # source.add_argument('--loc', action = 'store', type = str, help= 'Folder path for configfile and savefile location. (Will use current path if left empty.)', default=os.path.abspath(os.getcwd()))
    source.add_argument('--loc', nargs='?', default=os.getcwd())
    args = parser.parse_args()
    exppath = os.path.join(args.loc)

    S_RATE = 2000
    READ_LENGTH = 0.02
    
    dev = NoiseGenerator(rate=200, read_size=1)

    run(daq=dev, subject='', pipeline=pipeline, exppath=exppath)