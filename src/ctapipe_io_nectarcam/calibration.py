import numpy as np
import tables
from ctapipe.calib.camera.gainselection import ThresholdGainSelector
from ctapipe.containers import (
    CameraCalibrationContainer,
    CameraMonitoringContainer,
    MonitoringContainer,
    PixelStatisticsContainer,
    StatisticsContainer,
    TelescopeMonitoringContainer,
)
from ctapipe.core import TelescopeComponent
from ctapipe.core.traits import Bool, Float, FloatTelescopeParameter, Path
from pkg_resources import resource_filename

from .constants import HIGH_GAIN, LOW_GAIN, N_GAINS, N_PIXELS, PIXEL_INDEX
from .containers import NectarCAMDataContainer

__all__ = [
    "NectarCAMR0Corrections",
]


class NectarCAMR0Corrections(TelescopeComponent):
    """
    The base R0-level calibrator. Changes the r0 container.
    The R0 calibrator performs the camera-specific R0 calibration that is
    usually performed on the raw data by the camera server.
    This calibrator exists in ctapipe_io_nectarcam for testing and prototyping purposes.
    """

    calibration_path = Path(
        default_value=resource_filename(
            "ctapipe_io_nectarcam",
            "resources/calibrationfile_run3255_pedrun3255_gainrun3155_ctapipe027.hdf5",
        ),
        exists=True,
        directory_ok=False,
        allow_none=True,
        help="Path to calibration file",
    ).tag(config=True)

    calib_scale_high_gain = FloatTelescopeParameter(
        default_value=1.0, help="High gain waveform is multiplied by this number"
    ).tag(config=True)

    calib_scale_low_gain = FloatTelescopeParameter(
        default_value=1.0, help="Low gain waveform is multiplied by this number"
    ).tag(config=True)

    select_gain = Bool(
        default_value=False, help="Set to False to keep both gains."
    ).tag(config=True)

    gain_selection_threshold = Float(
        default_value=3500.0, help="Threshold for the ThresholdGainSelector."
    ).tag(config=True)

    apply_flatfield = Bool(
        default_value=True, help="Apply flatfielding coefficients."
    ).tag(config=True)

    def __init__(self, subarray, config=None, parent=None, **kwargs):
        """
        The R0 calibrator for NectarCAM data.
        Fill the r1 container.
        Parameters
        ----------
        """
        super().__init__(subarray=subarray, config=config, parent=parent, **kwargs)

        self.mon_data = None

        if self.select_gain:
            self.gain_selector = ThresholdGainSelector(
                threshold=self.gain_selection_threshold, parent=self
            )
        else:
            self.gain_selector = None

        if self.calibration_path is not None:
            self.mon_data = self._read_calibration_file(self.calibration_path)

    def calibrate(self, event: NectarCAMDataContainer):
        for tel_id in event.r0.tel:
            r1 = event.r1.tel[tel_id]
            # check if waveform is already filled
            if r1.waveform is None:
                r1.waveform = event.r0.tel[tel_id].waveform.copy()
                # Force a copy as v6 have waveform as float
                # so in this case r0 == r1 (in memory)

            r1.waveform = r1.waveform.astype(np.float32, copy=False)
            # do gain selection before converting to pe
            # like eventbuilder will do
            if self.select_gain and r1.selected_gain_channel is None:
                r1.selected_gain_channel = self.gain_selector(r1.waveform)
                r1.waveform = r1.waveform[r1.selected_gain_channel, PIXEL_INDEX]

            # apply monitoring data corrections,
            # subtract pedestal per sample and convert to pe
            if self.mon_data is not None:
                calibration = self.mon_data.tel[tel_id].camera.coefficients
                # pedestal subtraction and gain correction
                convert_to_pe(
                    waveform=r1.waveform,
                    calibration=calibration,
                    selected_gain_channel=r1.selected_gain_channel,
                )
                # flatfielding
                if self.apply_flatfield:
                    flatfield = self.mon_data.tel[
                        tel_id
                    ].camera.pixel_statistics.flatfield_image
                    apply_flatfield(
                        waveform=r1.waveform,
                        flatfield=flatfield,
                        selected_gain_channel=r1.selected_gain_channel,
                    )

            # do not use pixels that are broken in this run or have unusable
            # calibration. The `PixelStatusContainer` was removed in ctapipe
            # v0.27, the pixel status now lives on the R1 container.
            calibration = self.mon_data.tel[tel_id].camera.coefficients
            if r1.pixel_status is not None:
                hardware_failing_pixels = (r1.pixel_status & 0xC) == 0
            else:
                # no pixel-status information available: flag nothing as broken
                hardware_failing_pixels = np.zeros(N_PIXELS, dtype=bool)
            unusable_pixels = np.logical_and(
                hardware_failing_pixels,
                calibration.outlier_mask,
            )
            # set r1 waveforms to 0 for broken pixels
            if r1.selected_gain_channel is None:
                r1.waveform[unusable_pixels] = 0.0
            else:
                # pick the per-pixel unusable flag corresponding to the
                # selected gain channel of each pixel
                per_pixel = unusable_pixels[r1.selected_gain_channel, PIXEL_INDEX]
                if r1.waveform.ndim == 3:
                    # gain selection already happened in the file: the waveform
                    # has a leading channel axis (1, n_pixels, n_samples)
                    r1.waveform[0, per_pixel, :] = 0.0
                else:
                    r1.waveform[per_pixel] = 0.0

            # restore the (n_channels, n_pixels, n_samples) layout after gain
            # selection (ctapipe R1/DL0 waveform shape convention)
            if r1.waveform.ndim == 2:
                r1.waveform = r1.waveform[np.newaxis, ...]

            # needed for charge scaling in ctapipe dl1 calib
            if r1.selected_gain_channel is not None:
                relative_factor = np.empty(N_PIXELS)
                relative_factor[
                    r1.selected_gain_channel == HIGH_GAIN
                ] = self.calib_scale_high_gain.tel[tel_id]
                relative_factor[
                    r1.selected_gain_channel == LOW_GAIN
                ] = self.calib_scale_low_gain.tel[tel_id]
            else:
                relative_factor = np.empty((N_GAINS, N_PIXELS))
                relative_factor[HIGH_GAIN] = self.calib_scale_high_gain.tel[tel_id]
                relative_factor[LOW_GAIN] = self.calib_scale_low_gain.tel[tel_id]

            # Store the charge scaling factor in the repo-internal NectarCAM
            # container (the `event.calibration` tree was removed in ctapipe
            # v0.27).
            event.nectarcam.tel[tel_id].relative_factor = relative_factor

    @staticmethod
    def _read_calibration_file(path):
        """
        Read the correction from the NectarCAM calibration hdf5 file and populate
        the ctapipe monitoring containers.

        The file stores the pedestal / gain / unusable-pixel calibration in a
        ``/tel_X/coefficients`` table and the flatfield ``relative_gain_mean`` in
        a ``/tel_X/flatfield`` table. These are mapped onto the new
        ``CameraCalibrationContainer`` (coefficients) and the flatfield pixel
        statistics (``pixel_statistics.flatfield_image``) tree.
        """

        mon = MonitoringContainer()

        with tables.open_file(path) as f:
            tel_ids = [
                int(key[4:])
                for key in f.root._v_children.keys()
                if key.startswith("tel_")
            ]

            for tel_id in tel_ids:
                coefficients = f.root[f"/tel_{tel_id}/coefficients"].read()
                flatfield = f.root[f"/tel_{tel_id}/flatfield"].read()

                cc = CameraCalibrationContainer(
                    pedestal_offset=coefficients["pedestal_offset"][0],
                    factor=coefficients["factor"][0],
                    outlier_mask=coefficients["outlier_mask"][0].astype(bool),
                )
                pixel_statistics = PixelStatisticsContainer(
                    flatfield_image=StatisticsContainer(
                        mean=flatfield["relative_gain_mean"][0],
                    ),
                )
                mon.tel[tel_id] = TelescopeMonitoringContainer(
                    camera=CameraMonitoringContainer(
                        coefficients=cc,
                        pixel_statistics=pixel_statistics,
                    ),
                )

        return mon


def convert_to_pe(waveform, calibration, selected_gain_channel):
    if selected_gain_channel is None:
        waveform -= calibration.pedestal_offset
        waveform *= calibration.factor[:, :, np.newaxis]
    else:
        waveform = waveform - calibration.pedestal_offset[selected_gain_channel]
        waveform *= calibration.factor[selected_gain_channel, PIXEL_INDEX, np.newaxis]


def apply_flatfield(waveform, flatfield, selected_gain_channel):
    if selected_gain_channel is None:
        waveform *= flatfield.mean[:, :, np.newaxis]
    else:
        waveform *= flatfield.mean[selected_gain_channel, PIXEL_INDEX, np.newaxis]
