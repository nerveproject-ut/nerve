"""
Torch-free parts of the cross-sensor mapping: projecting 3D points into a camera and the
empirical stream delays.  Re-exported by ``mapping_utils``.
"""

import cv2
import numpy as np

from nerve.extraction.utils.cameraParams import Mapping


def empiric_delay_ms(sensor:str) -> int:
    """It has been saw that some streams have some constant temporal shift respect others.
    This function gets an empiric temporal offset, which is meaningful only when compared with the temporal offste of another stream.

    Args:
        sensor (str): the name of the sensor (same of names in mapping files)

    Returns:
        int: A temporal offset, in mS, to compensate constant tim shifts.
    """
    # actually, the only real shift involves only DAVIS data. All other streams do not show siginificant constant time shift respect each other (as seen so far.)
    if sensor == 'davis':
        return -500
    
    return 0


def mapPoints(points_3d:np.ndarray, target_mapping:Mapping) -> (np.ndarray):
    """ Given a vector of 3d points, returns coordinates as the dst camera sees those pixels.
    
    Returns:
        A vector containing pixel coords as seen from the dst camera, and the distance for each of this pixel
    """

    assert points_3d.ndim == 2
    assert points_3d.shape[1] == 3
    assert target_mapping is not None

    assert len(points_3d) > 0, "Apparently you didn't pass any point.. You should avoid this."

    pts = points_3d.astype(np.float32)

    # reproject 3d points to destination POV (to pixels)
    trans = target_mapping.extrinsics.trans_vector
    rot, _ = cv2.Rodrigues(target_mapping.extrinsics.rot_matrix)

    # Let's re-calculate (as estimation) the avg distance between the 3d surface and the new destination POV
    distances = np.linalg.norm(pts - trans, axis=1)

    if target_mapping.dst.is_fisheye:
        #print(pts.dtype, pts.shape)
        pts = np.expand_dims(pts, -2)
        #print("post: ", pts.shape, pts)
        dst_pixels, _ = cv2.fisheye.projectPoints(pts, rot, trans,
                        target_mapping.dst.intrinsics.matrix, 
                        target_mapping.dst.distortions.dist_vector)
    else:
        try:
            dst_pixels, _ = cv2.projectPoints(pts, rot, trans,
                            target_mapping.dst.intrinsics.matrix, 
                            target_mapping.dst.distortions.dist_vector)
        except:
            print("ERROR. points: {}:\n{}".format(points_3d.shape, points_3d))
            raise RuntimeError
        
    #print("distance: {} -->\tnew pix cords: {}".format(distance, dst_pixels))
    
    #print(dst_pixels.shape, dst_pixels)
    x = dst_pixels[:,0,0]
    y = dst_pixels[:,0,1]

    res = np.stack((x,y), axis=0).transpose()
    return res, distances
